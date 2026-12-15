#!/usr/bin/env python3
"""Blind prediction of E_dyn (sets B and N) and T (set N) of real TT-NN calls, using ONLY the paper's model
(paper_model.tex: Eqs. T, ttile, trw, tp, kcopy, tcomp, tmath, Edyn, Esync, Ecomp, ecomp, ematmul, Emove, Qp),
the paper's parameters (params.py) and the TT-NN / tt-metal source (local commit 1dca802d33).
Every count below is derived in POSTUPAK_BN.md (file:line references there). Deterministic; writes slepa_BN.csv.

Conventions (see POSTUPAK_BN.md, GAPS):
  * E_comp = 1024 * [N_unpack*e_unpack + sum_o N_op,o*e_op,o + N_pack*e_pack] + N_products*E_product
    (FPU e_op already contains operand unpacking -> n_u = 0 for FPU/matmul operand unpacks; every copy_tile,
    unary_bcast and partial reload is an explicit unpack pass n_u = 1).
  * matmul_block: E_product = 32^3*e_MAC - (2-u)*1024*e_unpack, u = operand tiles unpacked per inner product
    (paper's e_MAC/t_inner pattern: matmul_tiles, u = 2).  matmul_tiles (row-sum via MM): u = 2, no correction.
  * E_move = Q_r eps_r + Q_w eps_w + Q_mc eps_mc + Q_c2c eps_c2c; Q_mc counts deliveries (c_mc = k).
  * T (set N) = t_call + t_tile * ceil(N/n)  (t_call from params.py; T without it is in POSTUPAK_BN.md).
"""
import csv, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from params import Params  # noqa: E402

TILE_E = 1024          # elements per tile
TILE_B = 2048          # bytes per bf16 tile (Eq. Stile); uint16 tile is also 2048 B
MAC_PER_PRODUCT = 32 ** 3

UNARY = {"exp": "exp", "log": "log", "sqrt": "sqrt", "relu": "relu", "gelu": "gelu_acc", "tanh": "tanh",
         "sigmoid": "sigmoid", "silu": "silu", "abs": "abs", "square": "square", "reciprocal": "recip"}
T_KEY = {"gelu_acc": "geluacc", "recip": "recip", "tc_bf16_u16": "tc_bf16_u16"}
BOARD = {"n300": dict(ncores=64, grid="8x8", gx=8, gy=8), "p100a": dict(ncores=110, grid="11x10", gx=11, gy=10)}
SFPU_MUL_PROXY = "square"      # no paper parameter for the SFPU binary multiply (mul_binary_tile)


def split_work(units, ncores):
    """tt::tt_metal::split_work_to_cores: first (units % cores) cores get one unit more."""
    nc = min(units, ncores)
    q, r = divmod(units, nc)
    return [q + 1] * r + [q] * (nc - r)


def row_segments(counts, Wt):
    """number of distinct tile rows touched by each core's contiguous range (col-/scalar-bcast b reads)."""
    s, segs = 0, 0
    for n in counts:
        segs += (s + n - 1) // Wt - s // Wt + 1
        s += n
    return segs


class Acc:
    def __init__(self):
        self.N_sync = 0; self.N_unpack = 0; self.N_pack = 0; self.ops = {}; self.N_products = 0
        self.u = 2.0; self.fid = None; self.tiles_r = 0; self.tiles_w = 0; self.tiles_mc = 0; self.tiles_c2c = 0
        self.flags = []

    def op(self, key, n): self.ops[key] = self.ops.get(key, 0) + n


def energy(p, a):
    e_unp, e_pack = p.e_unpack, p.e_pack
    Ecomp = TILE_E * (a.N_unpack * e_unp + a.N_pack * e_pack + sum(n * p.e(k) for k, n in a.ops.items()))
    if a.N_products:
        e_prod = MAC_PER_PRODUCT * p.e("mac:" + a.fid) - (2.0 - a.u) * TILE_E * e_unp
        Ecomp += a.N_products * e_prod
    Esync = a.N_sync * p.eps_sync
    Emove = TILE_B * (a.tiles_r * p.eps["r"] + a.tiles_w * p.eps["w"] + a.tiles_mc * p.eps["mc"]
                      + a.tiles_c2c * p.eps["c2c"])
    pj = 1e-9  # pJ -> mJ
    return Esync * pj, Ecomp * pj, Emove * pj


# ----------------------------------------------------------------------------------------------- set B
def set_B(p, board):
    nc = BOARD[board]["ncores"]
    H, W = 4096, 8192; Ht, Wt = H // 32, W // 32; NT = Ht * Wt          # 128 x 256 = 32768 tiles
    per = split_work(NT, nc); tpc = max(per)
    out = {}

    for name, key in UNARY.items():                                     # unary_ng eltwise_sfpu.cpp
        a = Acc(); a.N_sync = NT; a.N_unpack = NT; a.op("sfpu:" + key, NT); a.N_pack = NT
        a.tiles_r = NT; a.tiles_w = NT
        out[name] = (a, nc, tpc)
    a = Acc(); a.N_sync = NT; a.N_unpack = NT; a.op("sfpu:tc_bf16_u16", NT); a.N_pack = NT   # typecast
    a.tiles_r = NT; a.tiles_w = NT; out["typecast_u16"] = (a, nc, tpc)

    for name, key in (("add", "fpu:add"), ("subtract", "fpu:sub")):     # binary_ng FPU, no bcast
        a = Acc(); a.N_sync = NT; a.op(key, NT); a.N_pack = NT; a.tiles_r = 2 * NT; a.tiles_w = NT
        out[name] = (a, nc, tpc)
    a = Acc(); a.N_sync = NT; a.N_unpack = 2 * NT; a.op("sfpu:" + SFPU_MUL_PROXY, NT); a.N_pack = NT
    a.tiles_r = 2 * NT; a.tiles_w = NT; a.flags.append("MISSING_PARAM sfpu binary mul (proxy sfpu:square); VERSION sfpu-mul since Jan-2026")
    out["multiply"] = (a, nc, tpc)

    # row bcast (ROW_B, LLK bcast): per tile unary_bcast<ROW>+pack, then binary op + pack; b tile read per tile
    for name, fpu in (("add_row", True), ("mul_row", False)):
        a = Acc(); a.N_sync = 2 * NT; a.N_unpack = NT; a.N_pack = 2 * NT; a.tiles_r = 2 * NT; a.tiles_w = NT
        if fpu: a.op("fpu:add", NT)
        else:
            a.N_unpack += 2 * NT; a.op("sfpu:" + SFPU_MUL_PROXY, NT)
            a.flags.append("MISSING_PARAM sfpu binary mul (proxy sfpu:square); VERSION sfpu-mul since Jan-2026")
        out[name] = (a, nc, tpc)
    # col bcast (COL_B): one b tile + one unary_bcast<COL> per (core, tile-row) segment
    S_col = row_segments(per, Wt)
    S_scal = len(per)                                                   # scalar: once per core
    for name, S, fpu in (("add_col", S_col, True), ("mul_col", S_col, False),
                         ("add_scal", S_scal, True), ("mul_scal", S_scal, False)):
        a = Acc(); a.N_sync = NT + S; a.N_unpack = S; a.N_pack = NT + S; a.tiles_r = NT + S; a.tiles_w = NT
        if fpu: a.op("fpu:add", NT)
        else:
            a.N_unpack += 2 * NT; a.op("sfpu:" + SFPU_MUL_PROXY, NT)
            a.flags.append("MISSING_PARAM sfpu binary mul (proxy sfpu:square); VERSION sfpu-mul since Jan-2026")
        out[name] = (a, nc, tpc)

    # reductions (default compute config: fp32_dest_acc=1, WH HiFi3 / BH HiFi4)
    fid_def = "HiFi3" if board == "n300" else "HiFi4"
    rows = split_work(Ht, nc)
    a = Acc(); a.N_sync = Ht; a.N_products = NT; a.u = 2.0; a.fid = fid_def; a.N_pack = Ht
    a.tiles_r = NT; a.tiles_w = Ht; a.flags.append(f"row-sum via matmul_tiles ({fid_def}); fp32_dest_acc")
    out["sum_row"] = (a, len(rows), max(rows))
    a = Acc(); a.N_sync = Ht; a.op("fpu:rmax_row", NT); a.N_pack = Ht; a.tiles_r = NT; a.tiles_w = Ht
    a.flags.append(f"reduce_tile MAX ROW ({fid_def}); fp32_dest_acc"); out["max_row"] = (a, len(rows), max(rows))
    cols = split_work(Wt, nc); chunk = 4                                # get_dest_reg_count: 16/2(half)/2(fp32)
    a = Acc(); a.N_sync = sum(math.ceil(c / chunk) for c in cols); a.op("fpu:rsum_col", NT); a.N_pack = Wt
    a.tiles_r = NT; a.tiles_w = Wt; a.flags.append(f"reduce_tile SUM COL ({fid_def}); fp32_dest_acc")
    out["sum_col"] = (a, len(cols), max(cols))

    a = Acc(); a.N_sync = NT; a.op("fpu:transpose", NT); a.N_pack = NT; a.tiles_r = NT; a.tiles_w = NT
    out["transpose"] = (a, nc, tpc)

    out["matmul"] = matmul_B(board)
    return out


def matmul_B(board):
    """ttnn.matmul (4096x1024) @ (1024x8192), DRAM interleaved, no program config, HiFi4, fp32_acc=0, l1_acc=0.
    Auto config = MatmulMultiCoreReuseMultiCastProgramConfig (create_simple_matmul_program_config)."""
    Mt, Kt, Nt = 128, 32, 256
    if board == "n300":
        gx, gy, pcM, pcN, obh, obw, kb, sbh, sbw = 8, 8, 16, 32, 8, 16, 4, 4, 2
    else:
        gx, gy, pcM, pcN, obh, obw, kb, sbh, sbw = 11, 10, 13, 24, 13, 24, 1, 1, 8
    return matmul_common(Mt, Kt, Nt, gx, gy, pcM, pcN, obh, obw, kb, sbh, sbw, "HiFi4")


def matmul_common(Mt, Kt, Nt, gx, gy, pcM, pcN, obh, obw, kb, sbh, sbw, fid):
    nby, nbx = -(-Mt // pcM), -(-Nt // pcN)                            # core rows / cols with work
    ncores = nbx * nby
    nblk = Kt // kb                                                     # K blocks (spill/reload, l1_acc off)
    ob_y, ob_x = pcM // obh, pcN // obw                                 # output blocks per core
    sub_per_blk = (obh // sbh) * (obw // sbw)
    tiles_core = pcM * pcN                                              # computed incl. padding
    a = Acc(); a.fid = fid
    a.N_products = ncores * tiles_core * Kt
    ct, rt = sbw, sbh                                                   # matmul_block ct_dim=w, rt_dim=h
    unp = rt * (1 + ct) if ct >= rt else ct * (1 + rt)                  # _llk_unpack_AB_matmul_ reuse
    a.u = unp / (ct * rt)
    a.N_pack = ncores * tiles_core * nblk
    a.N_unpack = ncores * tiles_core * (nblk - 1)                       # reload_from_cb_to_dst
    a.N_sync = ncores * ob_y * ob_x * nblk * sub_per_blk
    # in0: column-0 core of each row reads its rows (valid only) for every (bh,bw,kblock); mcast to nbx-1
    a.tiles_r = Mt * Kt * ob_x + Kt * Nt * ob_y
    a.tiles_mc = (nbx - 1) * (nby * ob_y * ob_x * nblk * obh * kb) + (nby - 1) * (nbx * ob_y * ob_x * nblk * kb * obw)
    a.tiles_w = Mt * Nt
    a.flags.append(f"2D-mcast {gx}x{gy}: pcM={pcM} pcN={pcN} out_blk={obh}x{obw} in0_bw={kb} sub={sbh}x{sbw} "
                   f"Kblk={nblk} u={a.u:.3f}")
    a._mm = dict(nbx=nbx, nby=nby, nblk=nblk, kb=kb, obh=obh, obw=obw, pcM=pcM, pcN=pcN, sub=sub_per_blk,
                 sbh=sbh, sbw=sbw, Kt=Kt)
    return (a, ncores, tiles_core)


# ----------------------------------------------------------------------------------------------- set N
def kcopy_ratio(p, n, r):
    """k_copy for N_r/N_w = r: linear between 1:1 (p.kcopy) and 2:1 (p.kcopy21, interpolated in n), clamped."""
    k11 = p.kcopy(n)
    xs = sorted(p.kcopy21)
    if n <= xs[0]: k21 = p.kcopy21[xs[0]]
    elif n >= xs[-1]: k21 = p.kcopy21[xs[-1]]
    else:
        i = max(j for j in range(len(xs)) if xs[j] <= n); x0, x1 = xs[i], xs[i + 1]
        k21 = p.kcopy21[x0] + (p.kcopy21[x1] - p.kcopy21[x0]) * (n - x0) / (x1 - x0)
    r = min(max(r, 1.0), 2.0)
    return k11 + (r - 1.0) * (k21 - k11)


def tcomp(p, nsync_per_tile, alpha_u, t_math, alpha_p):
    return nsync_per_tile * p.t_sync + max(alpha_u * p.t_unpack, t_math, alpha_p * p.t_pack)


def set_N(p, board):
    n = 56; NPC = 256; NT = n * NPC                                     # 14336 tiles, 256 per core
    # tau_c2c (paper Fig. dataMovementTime f; params.py p.tau_c2c(B, hop, noc)).  Reduce-W reader/writer: B = 1
    # (barrier / flush per tile), reader NoC0, writer NoC1, hop = 3 (measured hop nearest to the mean logical
    # Manhattan distance 4.4 between work core i = (i/7, i%7) and its shard core (i%8, i/8)); see GAP 9.
    HOP_W = 3
    tc2c_r = p.tau_c2c(1, hop=HOP_W, noc=0); tc2c_w = p.tau_c2c(1, hop=HOP_W, noc=1)
    tc2c_self = p.tau_c2c(1, hop=1, noc=0)                              # local self-read: nearest measured = hop 1
    out = {}

    def finish(name, a, cores, grid, N_out_per_core, t_r, t_w, t_c, k=1.0, extra=None):
        t_tile = max(k * max(t_r, t_w), t_c)
        T_ns = t_tile * N_out_per_core
        a._T = dict(t_r=t_r, t_w=t_w, t_comp=t_c, k=k, t_tile=t_tile, T_kernel_ms=T_ns * 1e-6,
                    T_ms=T_ns * 1e-6 + p.t_call_ms, **(extra or {}))
        out[name] = (a, cores, grid, N_out_per_core)

    for o, m in (("bc_add_row", "add"), ("bc_mul_row", "mul")):         # BcastShardedHOptimised
        a = Acc(); a.N_sync = n * 4 * 8; a.op(f"fpu:b{m}_row", NT); a.N_pack = NT; a.tiles_r = n * 4
        t_r = (4 / NPC) * p.tau("read", 4, 0, n)
        t_c = tcomp(p, 32 / NPC, 1, p.t_op(f"opf_b{m}_row"), 1)
        finish(o, a, n, "8x7", NPC, t_r, 0.0, t_c)
    for o, m in (("bc_add_scal", "add"), ("bc_mul_scal", "mul")):       # BcastMultiCoreHW, sharded in/out
        a = Acc(); a.N_sync = NT; a.op(f"fpu:b{m}_scal", NT); a.N_pack = NT; a.tiles_r = n
        t_r = (1 / NPC) * p.tau("read", 1, 0, n)
        t_c = tcomp(p, 1, 1, p.t_op(f"opf_b{m}_scal"), 1)
        finish(o, a, n, "8x7", NPC, t_r, 0.0, t_c)
    for o, m in (("bc_add_col", "add"), ("bc_mul_col", "mul")):         # BcastMultiCoreW, DRAM interleaved
        a = Acc(); a.N_sync = NT; a.op(f"fpu:b{m}_col", NT); a.N_pack = NT
        a.tiles_r = n * (64 + NPC); a.tiles_w = NT
        t_r = ((64 + NPC) / NPC) * p.tau("read", 1, 0, n); t_w = p.tau("write", 1, 1, n)
        k = kcopy_ratio(p, n, (64 + NPC) / NPC)
        t_c = tcomp(p, 1, 1, p.t_op(f"opf_b{m}_col"), 1)
        finish(o, a, n, "8x7", NPC, t_r, t_w, t_c, k)

    # reduce W on height-sharded L1 input (ReduceMultiCoreW reads via TensorAccessor -> NoC L1->L1)
    rows_pc, Wt = 8, 32
    a = Acc(); a.N_sync = n * rows_pc; a.N_products = NT; a.u = 2.0; a.fid = "HiFi4"; a.N_pack = n * rows_pc
    a.tiles_c2c = NT + n * rows_pc
    a.flags.append("row-sum via matmul_tiles HiFi4; reads/writes sharded L1 over NoC (c2c); tau_c2c B=1 hop=3 r:NoC0 w:NoC1")
    t_r = Wt * tc2c_r; t_w = 1 * tc2c_w
    t_c = tcomp(p, 1, Wt, Wt * p.t_op("opf_matmulHiFi4"), 1)
    finish("sum_row", a, n, "8x7", rows_pc, t_r, t_w, t_c)
    a = Acc(); a.N_sync = n * rows_pc; a.op("fpu:rmax_row", NT); a.N_pack = n * rows_pc; a.tiles_c2c = NT + n * rows_pc
    a.flags.append("reduce_tile MAX ROW HiFi4; reads/writes sharded L1 over NoC (c2c); tau_c2c B=1 hop=3 r:NoC0 w:NoC1")
    t_c = tcomp(p, 1, Wt, Wt * p.t_op("opf_rmax_row"), 1)
    finish("max_row", a, n, "8x7", rows_pc, Wt * tc2c_r, tc2c_w, t_c)
    # reduce H on width-sharded input: chunk 1, 4 columns x 64 rows per core, local NoC self-reads
    cols_pc, Ht = 4, 64
    a = Acc(); a.N_sync = n * cols_pc; a.op("fpu:rsum_col", NT); a.N_pack = n * cols_pc; a.tiles_c2c = NT
    a.flags.append("reduce_tile SUM COL HiFi4; local L1 self-reads over NoC counted c2c; tau_c2c B=1 hop=1(self) NoC0")
    t_c = tcomp(p, 1, Ht, Ht * p.t_op("opf_rsum_col"), 1)
    finish("sum_col", a, n, "8x7", cols_pc, Ht * tc2c_self, 0.0, t_c)
    # transpose WH sharded: no data movement
    a = Acc(); a.N_sync = NT; a.op("fpu:transpose", NT); a.N_pack = NT
    finish("transpose", a, n, "8x7", NPC, 0.0, 0.0, tcomp(p, 1, 1, p.t_op("opf_transpose"), 1))

    # matmul 2048^3 on 4x4, in0_block_w=4, sub 2x4, per_core 16x16, l1_acc off, FID
    for fid in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
        a, cores, tiles_core = matmul_common(64, 64, 64, 4, 4, 16, 16, 16, 16, 4, 2, 4, fid)
        mm = a._mm; Kt = mm["Kt"]
        nsync_t = (mm["nblk"] * mm["sub"]) / tiles_core
        t_c = tcomp(p, nsync_t, mm["nblk"] - 1, Kt * p.t_op("opf_matmul" + fid), mm["nblk"])
        # busiest data-movement core (0,0): RISCV_1 = in0 DRAM read (NoC1, B=block) + in0 mcast;
        # RISCV_0 = in1 DRAM read (NoC0, B=block) + in1 mcast + output write (NoC0, B=subblock)
        blk0 = mm["obh"] * mm["kb"]; blk1 = mm["kb"] * mm["obw"]
        r0 = Kt / mm["pcN"]; r1 = Kt / mm["pcM"]                       # tiles read per output tile
        t_r1 = r0 * p.tau("read", blk0, 1, mm["nby"]) + r0 * p.tau_mc(mm["nbx"] - 1, blk0)
        t_r0 = (r1 * p.tau("read", blk1, 0, mm["nbx"]) + r1 * p.tau_mc(mm["nby"] - 1, blk1)
                + 1 * p.tau("write", mm["sbh"] * mm["sbw"], 0, cores))
        k = kcopy_ratio(p, cores, (r0 + r1) / 1.0)
        finish("matmul_" + fid, a, cores, "4x4", tiles_core, t_r1, t_r0, t_c, k)
    return out


# ----------------------------------------------------------------------------------------------- main
COLS = ["board", "set", "kernel", "cores", "grid", "tiles_per_core_max", "T_pred_ms", "N_sync", "N_unpack_tiles",
        "N_pack_tiles", "N_op_tiles", "N_mac", "bytes_r", "bytes_w", "bytes_mc", "E_sync_mJ", "E_comp_mJ",
        "E_move_mJ", "Edyn_mJ", "flag"]
ORDER_B = ["abs", "add", "add_col", "add_row", "add_scal", "exp", "gelu", "log", "matmul", "max_row", "mul_col",
           "mul_row", "mul_scal", "multiply", "reciprocal", "relu", "sigmoid", "silu", "sqrt", "square", "subtract",
           "sum_col", "sum_row", "tanh", "transpose", "typecast_u16"]
ORDER_N = ["bc_add_col", "bc_add_row", "bc_add_scal", "bc_mul_col", "bc_mul_row", "bc_mul_scal", "matmul_LoFi",
           "matmul_HiFi2", "matmul_HiFi3", "matmul_HiFi4", "max_row", "sum_col", "sum_row", "transpose"]


def row(board, st, kernel, a, cores, grid, tpc, T_ms, p):
    Es, Ec, Em = energy(p, a)
    flags = list(a.flags)
    if a.tiles_c2c: flags.append(f"bytes_c2c={a.tiles_c2c * TILE_B}")
    return dict(board=board, set=st, kernel=kernel, cores=cores, grid=grid, tiles_per_core_max=tpc,
                T_pred_ms="" if T_ms is None else f"{T_ms:.6f}", N_sync=a.N_sync, N_unpack_tiles=a.N_unpack,
                N_pack_tiles=a.N_pack, N_op_tiles=sum(a.ops.values()) + a.N_products,
                N_mac=a.N_products * MAC_PER_PRODUCT, bytes_r=a.tiles_r * TILE_B, bytes_w=a.tiles_w * TILE_B,
                bytes_mc=a.tiles_mc * TILE_B, E_sync_mJ=f"{Es:.6f}", E_comp_mJ=f"{Ec:.6f}", E_move_mJ=f"{Em:.6f}",
                Edyn_mJ=f"{Es + Ec + Em:.6f}", flag="; ".join(flags))


def main():
    rows, details = [], {}
    for board in ("n300", "p100a"):
        p = Params(board)
        B = set_B(p, board)
        for k in ORDER_B:
            a, cores, tpc = B[k]
            rows.append(row(board, "B", k, a, cores, BOARD[board]["grid"], tpc, None, p))
        N = set_N(p, board)
        for k in ORDER_N:
            a, cores, grid, tpc = N[k]
            rows.append(row(board, "N", k, a, cores, grid, tpc, a._T["T_ms"], p))
            details[(board, k)] = a._T
    with open(os.path.join(HERE, "slepa_BN.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    if "-v" in sys.argv:
        for r in rows:
            print(f"{r['board']:6s} {r['set']} {r['kernel']:13s} Edyn={float(r['Edyn_mJ']):9.4f} mJ "
                  f"(comp {float(r['E_comp_mJ']):8.4f} move {float(r['E_move_mJ']):8.4f})  T={r['T_pred_ms']}")
        for (b, k), d in details.items():
            print(b, k, {x: round(v, 5) if isinstance(v, float) else v for x, v in d.items()})


if __name__ == "__main__":
    main()
