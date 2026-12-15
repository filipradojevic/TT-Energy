#!/usr/bin/env python3
"""Paper parameters (the values printed in the paper; measured on the parameter cards, one n300 and one p100a, before any validation run).
Only parameters are exposed here: no kernel measurement, no earlier prediction.

    from params import Params
    p = Params("n300")   # or "p100a"

Times in ns per tile (one core unless stated), energies in pJ, data movement energies in pJ per byte.
  p.t_op(key)        compute time of one tile operation on the math/SFPU engine [ns/tile]; keys: p.t_op_keys()
                     (opf_add, opf_sub, opf_mul, opf_badd_row, ..., opf_rsum_row, opf_transpose, opf_matmulLoFi..HiFi4 = one
                     matmul_tiles inner step, opf_exp, ..., opf_copy = copy_tile)
  p.e(key)           dynamic energy per element of one tile operation [pJ/element]; keys: p.e_keys()
                     fpu:<op>, sfpu:<op>, mac:<fidelity> [pJ per MAC], ...
  p.t_unpack, p.t_pack, p.t_sync      [ns/tile], exposed synchronization time per acquire/release event [ns]
  p.e_unpack, p.e_pack               [pJ/element]
  p.eps_sync                         [pJ per sync event] (p100a: below telemetry resolution, 0)
  p.eps                              dict r, w, mc, c2c [pJ/B]: DRAM read, DRAM write, multicast (per receiver byte), core-to-core
  p.tau(mode, B, noc, n)             tau_r (mode "read") / tau_w (mode "write") [ns/tile] per core, at B requests per barrier,
                                     NoC 0/1, n active cores
  p.kcopy(n)                         k_copy for one read tile per written tile (1:1), n cores
  p.kcopy21                          dict n -> k_copy for two read tiles per written tile (2:1), Fig. 4e (interpolate in n)
  p.tau_mc(k, nblk)                  multicast time [ns/tile] to k receivers, block of nblk tiles per barrier
  p.t_call_ms                        per-call host/dispatch overhead of one traced TT-NN call [ms]
  p.tau_c2c(B, hop=1, noc=0)         core-to-core (L1 -> L1 over the NoC) transfer time per tile [ns], B requests per barrier,
                                     measured on 56 cores (28 sender/receiver pairs, neighbouring cores, hop = 1, NoC0) for
                                     B = 1, 4, 16 (Fig. dataMovementTime f; log-linear in B between points, clamped outside);
                                     hop = 3 / 7 and noc = 1 only measured at B = 4 on 14 cores: p.tau_c2c_variants
Tile = 32 x 32 bf16 = 1024 elements = 2048 B."""
import contextlib, os, sys

_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "r30_valid")
sys.path.insert(0, _R); sys.path.insert(0, os.path.join(_R, "..", "..", "faza10_novi", "predikcija"))


@contextlib.contextmanager
def _cd(d):
    old = os.getcwd(); os.chdir(d)
    try: yield
    finally: os.chdir(old)


class Params:
    def __init__(self, b):
        with _cd(_R):
            import pandas as pd
            import provera_v2 as V2, provera_v3 as V3
            m = V3.M(b); B = m.B
            self._V = pd.read_csv(f"valops_tabela_{b}.csv").set_index("key").t_A16.to_dict()
            self._V.update(pd.read_csv(f"gelu2_tabela_{b}.csv").set_index("key").t_A16.to_dict())
            L = pd.read_csv(f"lad_tabela_{b}.csv").query("n == 16").set_index("const")
            self._E = L.value.to_dict()
        self.b = b; self._B = B
        self.t_unpack, self.t_pack, self.t_sync = B.t_unpack, B.t_pack, B.t_sync
        self.e_unpack, self.e_pack = B.e_unpack, B.e_pack
        self.eps_sync = B.eps_sync if b == "n300" else 0.0
        self.eps = dict(B.eps)
        self.t_call_ms = m.t_call
        self.kcopy21 = {"n300": {1: 1.14, 4: 1.13, 16: 1.17, 36: 1.33, 56: 1.52},
                        "p100a": {1: 1.15, 16: 1.14, 36: 1.17, 56: 1.24}}[b]

    def t_op_keys(self): return sorted(self._V)
    def e_keys(self): return sorted(self._E)
    def t_op(self, k): return float(self._V[k])
    def e(self, k): return float(self._E[k])
    def tau(self, mode, B, noc, n):
        with _cd(_R): return self._B.tau(mode, B, noc, n)
    def kcopy(self, n):
        with _cd(_R): return self._B.kcopy(n)
    def tau_mc(self, k, nblk): return self._B.tau_mc(k, nblk)
    def _c2c(self):
        if not hasattr(self, "_g"):
            import pandas as pd
            with _cd(_R): g = pd.read_csv(f"gap_tabela_{self.b}.csv")
            self._g = g[(g.plan == "gapc2c") & (g.BLK == 0)]
            v = self._g[(self._g.n == 14) & (self._g.B == 4)]
            self.tau_c2c_variants = {(int(r.hop), int(r.noc)): float(r.t_tile_ns) for r in v.itertuples()}
        return self._g
    def tau_c2c(self, B, hop=1, noc=0):
        import math
        g = self._c2c(); q = g[(g.n == 56) & (g.hop == 1) & (g.noc == 0)].set_index("B").t_tile_ns.sort_index()
        Bs = list(q.index); B = min(max(B, Bs[0]), Bs[-1])
        if B in Bs: t = float(q[B])
        else:
            lo = max(x for x in Bs if x < B); hi = min(x for x in Bs if x > B); f = (math.log(B) - math.log(lo)) / (math.log(hi) - math.log(lo))
            t = float(q[lo]) * (1 - f) + float(q[hi]) * f
        if (hop, noc) != (1, 0): t *= self.tau_c2c_variants[(hop, noc)] / self.tau_c2c_variants[(1, 0)]
        return t


if __name__ == "__main__":
    for b in ("n300", "p100a"):
        p = Params(b)
        print(b, "t_unpack/pack/sync", p.t_unpack, p.t_pack, round(p.t_sync, 2), "e_unpack/pack", p.e_unpack, p.e_pack,
              "eps_sync", p.eps_sync, "eps", p.eps, "t_call_ms", round(p.t_call_ms, 5))
        print("  t_op keys:", p.t_op_keys()); print("  e keys:", p.e_keys())
        print("  tau read B=2 noc0 n=56:", round(p.tau("read", 2, 0, 56), 1), " kcopy(56):", round(p.kcopy(56), 3), " tau_mc(3,64):", round(p.tau_mc(3, 64), 1))
