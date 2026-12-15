# Blind prediction, set A: derivation

Inputs used: `paper_model.tex` (the model, Eqs. referenced by their labels), `params.py` (the paper parameters, via its public interface only),
the kernel source, the tt-metal source at commit 1dca802d33, and the configuration columns (`kernel, grid, cores, env`) of
`../r30_valid/binval_plan_p100a.csv`. I did not look at any measurement of these kernels.
Script: `slepa_A.py` → `slepa_A.csv` (140 rows: 5 kernels × 14 core counts × 2 boards).

## 0. Common to all five kernels

### Problem size and work split
* ex3: `Ht = 128, Wt = 256, TILES = Ht*Wt = 32768` (ex3.cpp:69). ex2/ebinary: `TILES = 32768` (ex2.cpp:67). So **N = 32768 output tiles**.
* Work split: `split_work_to_cores(grid, TILES, true)` (ex3.cpp:78, ex2.cpp:101). In tt-metal (tt_metal/common/work_split.cpp:336-380)
  `units_per_core_group_1 = N / n`, and the `N % n` cores of group 1 get one tile more, so the busiest core has **⌈N/n⌉** tiles,
  which is exactly the factor of Eq. (`eq:T`). Values: 1→32768, 2→16384, 4→8192, 6→5462, 9→3641, 12→2731, 16→2048, 20→1639, 25→1311,
  30→1093, 36→911, 42→781, 49→669, 56→586.
* Grid `RxC` in the plan is passed as `HIGH_POWER_GRIDS` → `grid = {gx, gy}` (ex3.cpp:75, ex2.cpp:73); only n = gx·gy enters the model.

### Buffers and data format
* ex3: three DRAM buffers a, b, c of 32768 tiles each, page = 2048 B, `BufferType::DRAM`, interleaved (ex3.cpp:52-55, 79).
* ebinary: one set a, b, c of w tiles **per core**, DRAM, page 2048 B (ex2.cpp:49-52, 113).
* CBs of 2 tiles, `Float16_b` (bf16) (ex3.cpp:56-58, 81; ex2.cpp:53-55, 102) → S_tile = 2048 B (Eq. `eq:Stile`), 1024 elements per tile.
* No sharded data, no multicast, no core-to-core transfer.

### NoC assignment
* absdiff: reader `RISCV_1, NOC_0`; writer `RISCV_0, NOC_1` (ex3.cpp:85-88).
* ttnn_*: reader `RISCV_1, NOC_0`; writer `RISCV_0, NOC_1` (ex3.cpp:110-113).
* ebinary: reader `RISCV_0, NOC::RISCV_0_default`, writer `RISCV_1, NOC::RISCV_1_default` (ex2.cpp:105-108);
  `RISCV_0_default = 0`, `RISCV_1_default = 1` (tt_metal/api/tt-metalium/kernel_types.hpp:33-34) → reader NoC0, writer NoC1.
* So all five kernels use the favourable assignment rd0/wr1.
* The plan's `PM_B=1 PM_NOC_R=0` for ebinary is read at ex2.cpp:66 but used only in the `pairmul` branch (ex2.cpp:81-99); it has no effect on ebinary.

## 1. Data movement per output tile (same for all five)

| kernel | reader loop | per output tile | barrier |
|---|---|---|---|
| absdiff | ps_reader.cpp:15-23 | `noc_async_read_tile` A (l.18) + B (l.19) | one `noc_async_read_barrier` (l.20) after both |
| ttnn_* | reader_interleaved_no_bcast.cpp:101-126 (SRC_SHARDED=0, SRC_SHARDED_B=0 per ex3.cpp:109) | `noc.async_read` src (l.105) + src_b (l.111) | one `noc.async_read_barrier` (l.119) |
| ebinary | read_tiles.cpp:42-57 | `noc.async_read` in0 (l.49) + in1 (l.51) | one `noc.async_read_barrier` (l.53) |

`experimental::Noc::async_read` is a plain `noc_async_read` on the kernel's NoC (tt_metal/hw/inc/experimental/noc.h:116-137), so the
three readers are equivalent.

| kernel | writer loop | per output tile | barrier |
|---|---|---|---|
| absdiff | ps_writer.cpp:11-16 | `noc_async_write_tile` (l.13) | `noc_async_write_barrier` (l.14) |
| ttnn_* | writer_interleaved_no_bcast.cpp:65-74 (DST_SHARDED=0) | `noc.async_write` (l.70) | `noc.async_write_barrier` (l.72) |
| ebinary | write_tile.cpp:28-40 | `noc.async_write` (l.32) | `noc.async_write_barrier` (l.33) |

Hence, per output tile:
* reader: path r, **N_r = 2 tiles, B_r = 2** requests per barrier, NoC0;
* writer: path w, **N_w = 1 tile, B_w = 1**, NoC1;
* N_r/N_w = 2 → **k_copy = p.kcopy21(n)** (2:1), as the paper says k_copy depends on N_r/N_w and Fig. 4e gives a 2:1 curve.

Equations (`eq:trw`, `eq:tp`):
* t_read = 2 · τ_r(B=2, NoC0, n)
* t_write = 1 · τ_w(B=1, NoC1, n)
* k_copy = kcopy21 interpolated piecewise-linearly in n between the given points
  (n300: 1, 4, 16, 36, 56; p100a: 1, 16, 36, 56) — GAP G3.

Example n300, n=1: τ_r(2,0,1)=280.0 → t_read = 560.0 ns; τ_w(1,1,1)=511.9 ns; k=1.14 → k·max = 638.4 ns.
Example p100a, n=56: τ_r(2,0,56)=356.6 → t_read = 713.3 ns; τ_w(1,1,56)=444.7 ns; k=1.24 → 884.5 ns.

## 2. Compute per output tile

### ttnn_add / ttnn_sub / ttnn_mul
eltwise_binary_no_bcast.cpp, with compile arg `num_tiles_per_cycle = 1` (ex3.cpp:115 `compile_args = {1u, 0u}`), and
`BINARY_OP = add_tiles | sub_tiles | mul_tiles`, all activation macros empty (ex3.cpp:106-108; `PREPROCESS_0` empty in eltwise_utils.hpp:10-11):
* per tile (l.66-68 → `process_tiles(1)`, l.34-62): `tile_regs_acquire` (l.46), one FPU binary op (l.48), `tile_regs_commit` (l.51),
  `tile_regs_wait` (l.53), `pack_tile` (l.55), `tile_regs_release` (l.57).
* One compute step: FPU op o ∈ {add, sub, mul} (which unpacks both operands with it), one pack, **1 sync event per tile**.
* HiFi4, fp32 dest off (ex3.cpp:115).

### ebinary
tiles_add.cpp:34-57: `tile_regs_acquire` (l.41), `add_tiles` (l.43), commit/wait (l.45-46), `pack_tile` (l.50), `tile_regs_release` (l.56).
Same as ttnn_add: FPU add + pack, 1 sync event per tile, HiFi4 (ex2.cpp:109).

### absdiff
ps_compute.cpp with `DO_ABS` (ex3.cpp:89): per tile (l.17-33) `tile_regs_acquire` (l.21), `sub_tiles` (l.22, FPU), `abs_tile(0)` (l.24, SFPU on
the destination register, no new unpack), commit/wait (l.26-27), `pack_tile` (l.28), `tile_regs_release` (l.29).
* One compute step with two operations {sub (FPU), abs (SFPU)}, one pack, **1 sync event per tile**.

### Time (Eqs. `eq:tmath`, `eq:tcomp`)
* N_sync/N = 1, α_u = α_p = 1 (one unpack, one pack per output tile).
* t_math = Σ t_op: add → t_op(opf_add); sub → opf_sub; mul → opf_mul; absdiff → opf_sub + opf_abs.
* t_comp = t_sync + max{t_unpack, t_math, t_pack}.

| board | kernel | t_math [ns] | t_comp [ns] | winner inside max |
|---|---|---|---|---|
| n300 | add | 68.76 | 90.09 | math |
| n300 | sub | 68.73 | 90.06 | math |
| n300 | mul | 84.01 | 105.34 | math |
| n300 | absdiff | 68.73+135.00 = 203.73 | 225.06 | math |
| p100a | add | 26.77 | 51.37 | pack (37.44) |
| p100a | sub | 26.76 | 51.37 | pack |
| p100a | mul | 61.22 | 75.15 | math |
| p100a | absdiff | 26.76+90.94 = 117.70 | 131.63 | math |

(t_sync = 21.33 / 13.93 ns, t_unpack = 37.77 / 27.01 ns, t_pack = 64.58 / 37.44 ns for n300 / p100a.)

## 3. Tile time and kernel time (Eqs. `eq:ttile`, `eq:T`)
* t_tile = max{k_copy · max(t_read, t_write), t_comp}.
* For every kernel, n and board, k_copy·max(t_read,t_write) (≥ 506 ns) exceeds t_comp (≤ 225 ns), so **all 140 points are data-movement
  bound** and T is the same for the five kernels at a given (board, n). The model therefore predicts identical T for absdiff, ttnn_add,
  ttnn_sub, ttnn_mul and ebinary.
* T = t_tile · ⌈N/n⌉. Examples: n300 n=1: 638.42 ns × 32768 = 20.92 ms; n=16: 748.34 × 2048 = 1.533 ms; n=56: 1616.25 × 586 = 0.947 ms.
  p100a n=1: 16.59 ms; n=16: 1.071 ms; n=56: 0.518 ms.
* No launch/dispatch overhead added (the paper's Eq. `eq:T` has none) — GAP G7.

## 4. Dynamic energy (Eqs. `eq:Edyn`, `eq:Esync`, `eq:Ecomp`, `eq:ecomp`, `eq:Emove`, `eq:Qp`)
Totals over all cores for one kernel execution; independent of n.
* E_sync = N_sync · ε_sync, N_sync = 32768; ε_sync = 0 on both boards (paper Table "--", params `eps_sync = 0.0`) → E_sync = 0.
* E_comp = W · ε_comp, W = 32768 · 1024 = 33 554 432 elements, one step.
  * FPU-only step (add/sub/mul, ebinary): n_u = 0 (paper: FPU energy includes operand unpacking) → ε_comp = ε_fpu:o + ε_pack.
  * absdiff: ε_comp = ε_fpu:sub + ε_sfpu:abs + ε_pack with n_u = 0 (GAP G1).
* E_move = Q_r ε_r + Q_w ε_w, Q_r = 2048 · 32768 · 2 = 134 217 728 B, Q_w = 2048 · 32768 = 67 108 864 B (c_p = 1).

| board | kernel | ε_comp [pJ/el] | E_comp [mJ] | E_move [mJ] | E_dyn [mJ] |
|---|---|---|---|---|---|
| n300 | add / ebinary | 51.30+26.88 = 78.18 | 2.623 | 6.255+3.355 = 9.610 | 12.233 |
| n300 | sub | 51.99+26.88 = 78.87 | 2.646 | 9.610 | 12.256 |
| n300 | mul | 93.59+26.88 = 120.47 | 4.042 | 9.610 | 13.652 |
| n300 | absdiff | 51.99+29.01+26.88 = 107.87 | 3.620 | 9.610 | 13.230 |
| p100a | add / ebinary | 17.70+4.74 = 22.44 | 0.753 | 3.517+1.570 = 5.087 | 5.840 |
| p100a | sub | 17.40+4.74 = 22.14 | 0.743 | 5.087 | 5.830 |
| p100a | mul | 32.64+4.74 = 37.38 | 1.254 | 5.087 | 6.341 |
| p100a | absdiff | 17.40+5.17+4.74 = 27.31 | 0.916 | 5.087 | 6.003 |

(ε_r/ε_w = 46.6/50.0 pJ/B n300, 26.2/23.4 pJ/B p100a.) The `e()` keys `pack` and attribute `e_pack` agree; I used `p.e_pack`.

## 5. Per-kernel summary
* **absdiff**: 2 DRAM reads (B=2, NoC0) + 1 DRAM write (B=1, NoC1) per tile, k_copy 2:1; one step sub(FPU)+abs(SFPU)+pack, 1 sync.
  Data-movement bound everywhere; E_dyn 13.23 mJ (n300), 6.00 mJ (p100a).
* **ttnn_add / ttnn_sub / ttnn_mul**: same data movement; one FPU step + pack, 1 sync. Data-movement bound; E_dyn 12.23 / 12.26 / 13.65 mJ (n300),
  5.84 / 5.83 / 6.34 mJ (p100a).
* **ebinary**: same data movement (per-core buffers, rd NoC0 / wr NoC1, B_r = 2, B_w = 1) and same compute as ttnn_add → identical prediction.

## GAPS (choices the paper does not determine)
* **G1 — mixed FPU+SFPU step (absdiff), n_u and α_u.** The paper defines n_u = 0 for FPU steps and n_u = 1 for unary SFPU steps, but not for
  a step that has an FPU op followed by an SFPU op on the same destination register. Chosen: n_u = 0 (the FPU op already includes the
  operand unpack; `abs_tile` works on the destination register without a new unpack), α_u = 1, and t_math = t_sub + t_abs (Eq. `eq:tmath`
  sums the operations of a step). Whether the SFPU op time measured "with unpack-only reference" adds linearly to an FPU op time
  is not stated.
* **G2 — time of an FPU op vs. its unpack.** t_op of an FPU op is measured with its operand unpacking included, but Eq. `eq:tcomp` still
  puts t_unpack as a separate term in the max. I applied Eq. `eq:tcomp` literally (max{t_unpack, t_op, t_pack}); this only matters for
  which term wins and here never changes the result (all points data-movement bound).
* **G3 — k_copy for 2:1 vs n.** params give kcopy21 only at n ∈ {1,4,16,36,56} (n300) / {1,16,36,56} (p100a) ("interpolate in n"); the paper
  gives the 2:1 values only in Fig. 4e. Chosen: piecewise-linear interpolation in n. The paper also does not say for which B_r/B_w the
  2:1 coefficient applies (it is a median over B_p); used as is for B_r = 2, B_w = 1.
* **G4 — B with two different read streams.** τ_r(B, n) is measured on a read-only kernel with B requests per barrier; here the two requests
  per barrier go to two different buffers (A and B). Chosen: t_read = N_r · τ_r(B_r = 2), i.e. the B_r = 2 per-tile time applies regardless
  of which buffers the requests target.
* **G5 — DRAM access pattern / bank mapping.** The model uses τ(B, NoC, n) independent of which DRAM pages each core touches. In ebinary every
  core has its own buffers and starts at page 0, so all cores walk the DRAM banks in lockstep, while ex3 cores read disjoint contiguous ranges
  of one shared buffer. The paper has no term for this; both are predicted the same.
* **G6 — Definition of one synchronization event.** Taken as one `tile_regs_acquire … tile_regs_release` cycle (acquire/commit/wait/release),
  matching the paper's "one synchronization event per output tile" in its t_sync kernel. CB waits/pushes/pops are not counted.
* **G7 — Launch overhead / pipeline fill.** Eq. `eq:T` has no per-launch dispatch overhead and no pipeline fill/drain; none added
  (params expose `t_call_ms` for traced TT-NN calls, which the paper section given does not use, and these are non-traced Metalium launches).
* **G8 — Math fidelity and input data.** All kernels compile with HiFi4. The paper gives fidelity dependence only for matmul; t_op/ε for
  mul (FPU multiply, fidelity-dependent in hardware) is used as the single value in params without knowing its fidelity. Likewise input data
  here are uniform in [-1, 1] (ex3.cpp:127-128, ex2.cpp:114-115) whereas compute energies were measured with N(0,1) data; no correction.
* **G9 — Static/constant power and core-count dependence of energy.** Not part of this task (E_stat added later); E_dyn is predicted
  independent of n because the paper's per-byte and per-element energies do not depend on n.
* **G10 — Per-tile ratio vs per-busiest-core.** Eq. `eq:T` uses ⌈N/n⌉; with split_work_to_cores the busiest cores have exactly ⌈N/n⌉ tiles,
  so no choice was needed; τ(·, n) is evaluated at n = number of occupied cores, also for the cores with one tile fewer.

## Confirmation
I did not open, list or grep anything under `EnergyModel/data/`, any file with the forbidden name fragments, any `.md` in `validacija/` outside
this folder, `TensRadCasopis.tex`, or `~/.claude/`. `params.py` imports modules from `r30_valid/` when run; I only used its public interface and
did not open those modules. From the plan CSV I used only `kernel, grid, cores, env` (the `probe_iters` column was not used).
