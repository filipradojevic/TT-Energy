#!/usr/bin/env python3
"""Blind prediction, set A: execution time T and dynamic energy E_dyn of ONE kernel execution for the five binary
kernels (absdiff, ttnn_add, ttnn_sub, ttnn_mul, ebinary) x 14 core counts x 2 boards, using only the model in
paper_model.tex and the parameters exposed by params.py. No measurement of these kernels is used.

Derivation (counts per output tile, from the kernel source) is documented in POSTUPAK_A.md.
Run:  python3 slepa_A.py   -> writes slepa_A.csv next to this script.
"""
import csv, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from params import Params  # noqa: E402

PLAN = os.path.join(HERE, "..", "r30_valid", "binval_plan_p100a.csv")  # configuration columns only
S_TILE = 32 * 32 * 2          # Eq. (Stile), bytes per bf16 tile
ELEM = 32 * 32                # elements per tile
N_TILES = 32768               # ex3.cpp:69 (Ht*Wt = 128*256) and ex2.cpp:67 (TILES) -> total output tiles N

# Per-kernel description extracted from source (see POSTUPAK_A.md for file:line references).
#   reads : list of (N_p tiles per output tile, B_p requests per barrier, NoC) for the DRAM read path (reader)
#   writes: same for the DRAM write path (writer)
#   ops   : operations of the single compute step: (t_op key, e key, kind) ; kind FPU or SFPU
#   sync_per_tile: dst-register acquire->release cycles per output tile
#   alpha_u, alpha_p: unpack / pack operations per output tile (Eq. tcomp)
#   n_u   : unpack passes counted in energy (Eq. ecomp); FPU op energy already includes unpacking
COMMON_DM = dict(reads=[(2, 2, 0)], writes=[(1, 1, 1)])
KERNELS = {
    "absdiff":  dict(COMMON_DM, ops=[("opf_sub", "fpu:sub", "FPU"), ("opf_abs", "sfpu:abs", "SFPU")],
                     sync_per_tile=1, alpha_u=1, alpha_p=1, n_u=0),
    "ttnn_add": dict(COMMON_DM, ops=[("opf_add", "fpu:add", "FPU")], sync_per_tile=1, alpha_u=1, alpha_p=1, n_u=0),
    "ttnn_sub": dict(COMMON_DM, ops=[("opf_sub", "fpu:sub", "FPU")], sync_per_tile=1, alpha_u=1, alpha_p=1, n_u=0),
    "ttnn_mul": dict(COMMON_DM, ops=[("opf_mul", "fpu:mul", "FPU")], sync_per_tile=1, alpha_u=1, alpha_p=1, n_u=0),
    "ebinary":  dict(COMMON_DM, ops=[("opf_add", "fpu:add", "FPU")], sync_per_tile=1, alpha_u=1, alpha_p=1, n_u=0),
}


def interp(d, n):
    """Piecewise-linear interpolation of k_copy(2:1) in n (GAP: method not given by the paper); clamp outside."""
    xs = sorted(d)
    if n <= xs[0]:
        return d[xs[0]]
    if n >= xs[-1]:
        return d[xs[-1]]
    for a, b in zip(xs, xs[1:]):
        if a <= n <= b:
            return d[a] + (d[b] - d[a]) * (n - a) / (b - a)


def kcopy_for(p, n_r, n_w, n):
    """k_copy selection (Eq. kcopy text): 1 if only one processor touches DRAM; 1:1 -> p.kcopy(n); 2:1 -> p.kcopy21."""
    if n_r == 0 or n_w == 0:
        return 1.0
    ratio = n_r / n_w
    if ratio == 1:
        return p.kcopy(n)
    if ratio == 2:
        return interp(p.kcopy21, n)
    raise ValueError(f"no k_copy for N_r/N_w = {ratio}")


def predict(p, spec, n):
    tiles_max = math.ceil(N_TILES / n)                                       # Eq. (T): ceil(N/n)
    # Eq. (trw), (tp): t = sum_p N_p * tau_p(B_p, n)
    t_r = sum(Np * p.tau("read", B, noc, n) for Np, B, noc in spec["reads"])
    t_w = sum(Np * p.tau("write", B, noc, n) for Np, B, noc in spec["writes"])
    n_r = sum(Np for Np, _, _ in spec["reads"]); n_w = sum(Np for Np, _, _ in spec["writes"])
    k = kcopy_for(p, n_r, n_w, n)
    # Eq. (tmath), (tcomp)
    t_math = sum(p.t_op(tk) for tk, _, _ in spec["ops"])
    t_comp = spec["sync_per_tile"] * p.t_sync + max(spec["alpha_u"] * p.t_unpack, t_math, spec["alpha_p"] * p.t_pack)
    mem = k * max(t_r, t_w)
    t_tile = max(mem, t_comp)                                                # Eq. (ttile)
    limit = "data movement" if mem >= t_comp else "compute"
    T_ms = t_tile * tiles_max * 1e-6                                         # Eq. (T), ns -> ms
    # Energy (whole kernel execution, all cores)
    N_sync = spec["sync_per_tile"] * N_TILES
    E_sync = N_sync * p.eps_sync                                             # Eq. (Esync), pJ
    eps_comp = spec["n_u"] * p.e_unpack + sum(p.e(ek) for _, ek, _ in spec["ops"]) + p.e_pack   # Eq. (ecomp)
    W = N_TILES * ELEM
    E_comp = W * eps_comp                                                    # Eq. (Ecomp), pJ
    Q_r = S_TILE * N_TILES * n_r                                             # Eq. (Qp), c_p = 1
    Q_w = S_TILE * N_TILES * n_w
    E_move = Q_r * p.eps["r"] + Q_w * p.eps["w"]                             # Eq. (Emove), pJ
    pj2mj = 1e-9
    return dict(tiles_per_core_max=tiles_max, t_read_ns=t_r, t_write_ns=t_w, k_copy=k, t_comp_ns=t_comp,
                t_tile_ns=t_tile, limit=limit, T_pred_ms=T_ms, N_sync=N_sync, E_sync_mJ=E_sync * pj2mj,
                E_comp_mJ=E_comp * pj2mj, E_move_mJ=E_move * pj2mj,
                Edyn_mJ=(E_sync + E_comp + E_move) * pj2mj)       # Eq. (Edyn)


def main():
    with open(PLAN) as f:
        plan = [(r["kernel"].removeprefix("bin_"), r["grid"], int(r["cores"])) for r in csv.DictReader(f)]
    cols = ["board", "set", "kernel", "cores", "grid", "tiles_per_core_max", "t_read_ns", "t_write_ns", "k_copy",
            "t_comp_ns", "t_tile_ns", "limit", "T_pred_ms", "N_sync", "E_sync_mJ", "E_comp_mJ", "E_move_mJ", "Edyn_mJ"]
    rows = []
    for board in ("n300", "p100a"):
        p = Params(board)
        for kern, grid, n in plan:
            r = predict(p, KERNELS[kern], n)
            rows.append(dict(board=board, set="A", kernel=kern, cores=n, grid=grid, **r))
    fmt = {"t_read_ns": 2, "t_write_ns": 2, "k_copy": 4, "t_comp_ns": 2, "t_tile_ns": 2, "T_pred_ms": 4,
           "E_sync_mJ": 4, "E_comp_mJ": 4, "E_move_mJ": 4, "Edyn_mJ": 4}
    with open(os.path.join(HERE, "slepa_A.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, fmt[k]) if k in fmt else v) for k, v in r.items()})
    print(f"wrote {len(rows)} rows to slepa_A.csv")


if __name__ == "__main__":
    main()
