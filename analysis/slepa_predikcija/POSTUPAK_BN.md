# Blind prediction of TT-NN operations: sets B and N (procedure)

Inputs used: `paper_model.tex` (model and equation labels), `params.py` (interface only: `Params(board)`, `.e()`,
`.t_op()`, `.tau()`, `.tau_mc()`, `.kcopy()`, `.kcopy21`, `.eps`, `.t_*`, `.e_unpack/.e_pack`, `.t_call_ms`),
`faza12_ttnn/ttnn_op_run.py` (what the call is), and tt-metal at local commit **1dca802d33**.
No measurement of these operations was opened. Script: `slepa_BN.py` (deterministic) -> `slepa_BN.csv`.

All paths below are relative to `~/tt-metal/`. `ttnn/.../` = `ttnn/cpp/ttnn/operations/`.

## 0. What is executed (ttnn_op_run.py)

* **Set B** (no `nv_` prefix): no grid override, so the full worker grid is used (n300 8x8 = 64, p100a 11x10 = 110).
  The input is `(1,1,4096,8192)` bf16 TILE in DRAM interleaved (lines 26, 33-35, 55-57). That is Ht = 128, Wt = 256,
  **NT = 32768 tiles**, S_tile = 2048 B (Eq. `eq:Stile`).
  * Unary ops get `fast_and_approximate_mode=False` where the op accepts it (lines 37-43, 99-106).
  * Binary ops: `fn(x, y)` with the same shape (lines 109-111).
  * Broadcasts: `b` is `(1,1,1,W)`, `(1,1,H,1)` or `(1,1,1,1)` (lines 112-114).
  * Reductions use default compute configs (lines 115-117).
  * matmul: `(4096x1024)@(1024x8192)`, so Mt = 128, Kt = 32, Nt = 256. HiFi4, fp32_dest_acc = 0, packer_l1_acc = 0,
    no program config (lines 120-122).
* **Set N** (`nv_*`): `TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=7,6` gives an 8x7 grid of 56 cores (lines 20-21).
  NV_S = 2 gives 256 tiles per core and NT = 14336 (line 66).
  * bc_*_row: width-sharded a `(2048,7168)`, so per core Ht = 64, Wt = 4. b is `(32,7168)` in DRAM. `BcastOpDim.H`. Lines 67-69.
  * bc_*_scal: height-sharded a `(14336,1024)`, so per core Ht = 8, Wt = 32. b is one tile in DRAM. `HW`. Lines 70-72.
  * bc_*_col: a `(2048,7168)` and b `(2048,32)`, both DRAM interleaved. `W`. Lines 73-75.
  * sum_row / max_row: height-sharded `(14336,1024)`, `dim=-1`, HiFi4, fp32_dest_acc = 0. Lines 60-61, 76-78.
  * sum_col: width-sharded `(2048,7168)`, `dim=-2`, HiFi4, fp32_dest_acc = 0. Lines 79-81.
  * transpose: height-sharded `(14336,1024)`. Lines 82-84.
  * matmul: 2048^3 (Mt = Kt = Nt = 64) in DRAM, on a 4x4 grid. `in0_block_w=4`, subblock 2x4, `per_core_M=N=16`,
    FID taken from env, fp32_dest_acc = 0, l1_acc = 0. Lines 85-91.

## 1. Model as applied (equation labels from paper_model.tex)

* E_dyn = E_sync + E_comp + E_move (`eq:Edyn`). E_sync = N_sync * eps_sync (`eq:Esync`), and **eps_sync = 0 in
  params.py on both boards**, so E_sync = 0.
* E_comp = sum_s W_s (n_u e_unpack + sum_o e_op,o + e_pack) (`eq:Ecomp`, `eq:ecomp`), per element, W_s = tiles x 1024.
  * For an FPU op, the operand unpack is inside e_op (n_u = 0).
  * Every explicit unpack pass counts as e_unpack (n_u = 1). This covers copy_tile, unary_bcast, and reloading matmul
    partials.
  * In the script: `E_comp = 1024*(N_unpack e_unpack + sum N_op e_op + N_pack e_pack) + N_products * E_product`.
* matmul step: e_op = 32K e_MAC (`eq:ematmul`). This corresponds to E_product = 32^3 e_MAC per tile product, with a
  matmul_block correction (GAP 3).
* E_move = sum_p Q_p eps_p, Q_p = c_p S_tile sum N_s N_p,s (`eq:Emove`, `eq:Qp`).
  * c_mc = k is applied by counting **deliveries**: (receivers) x (tiles).
  * Sharded data that stays in the local L1 and is read in place (CB on a shard) moves nothing (`sh` path).
* Time (set N only): T = t_tile ceil(N/n) (`eq:T`), t_tile = max{k_copy max(t_r,t_w), t_comp} (`eq:ttile`),
  t_r/t_w = sum_p N_p tau_p (`eq:trw`, `eq:tp`, `eq:taup`), k_copy (`eq:kcopy`),
  t_comp = N_sync/N t_sync + max(alpha_u t_unpack, t_math, alpha_p t_pack) (`eq:tcomp`, `eq:tmath`).
  For matmul, t_math = K t_inner, with t_inner = `t_op("opf_matmul"+FID)`.
  The reported T_pred also adds `t_call_ms` from params.py (GAP 10).

Parameter values the result depends on (from params.py):

| key | n300 | p100a | | key | n300 | p100a |
|---|---|---|---|---|---|---|
| e_unpack / e_pack pJ/el | 31.15 / 26.88 | 10.26 / 4.74 | | eps r / w / c2c / mc pJ/B | 46.6/50.0/13.7/8.87 | 26.2/23.4/4.67/3.41 |
| sfpu exp/log/sqrt | 160.6/146.1/223.8 | 44.1/44.7/55.7 | | fpu add/sub/mul | 51.3/52.0/93.6 | 17.7/17.4/32.6 |
| sfpu relu/abs/square | 35.7/29.0/47.2 | 5.1/5.2/14.2 | | fpu badd/bmul row | 48.2/80.7 | 16.7/27.3 |
| sfpu gelu_acc/tanh/recip | 606.3/114.1/124.5 | 159.3/31.5/23.7 | | fpu badd/bmul scal | 34.6/71.0 | 13.1/24.3 |
| sfpu sigmoid/silu | 316.2/332.8 | 71.7/73.8 | | fpu badd/bmul col | 45.7/86.2 | 15.8/29.6 |
| sfpu tc_bf16_u16 | 11.85 | 6.12 | | fpu rmax_row/rsum_col/rsum_row | 42.7/55.4/132.7 | 15.2/18.6/47.4 |
| fpu transpose | 30.2 | 10.5 | | mac LoFi/HiFi2/HiFi3/HiFi4 pJ | 2.62/4.17/5.39/6.52 | 0.96/1.50/1.95/2.40 |
| t_unpack/t_pack/t_sync ns | 37.77/64.58/21.33 | 27.01/37.44/13.93 | | t_call ms | 0.00806 | 0.00785 |
| tau_r(1,NoC0,56) / tau_r(4) ns | 611.8 / 537.1 | 428.5 / 353.0 | | tau_w(1,NoC1,56) ns | 812.2 | 444.7 |
| tau_c2c(1,hop1,NoC0) / (1,hop3,NoC0) / (1,hop3,NoC1) ns | 243.6 / 439.1 / 463.4 | 211.2 / 237.3 / 399.7 | | k_copy(56) 1:1 / 2:1 | 1.412 / 1.52 | 1.36 / 1.24 |

## 2. Set B (Edyn only)

Work split: `split_work_to_cores` hands NT tiles to all cores. The first NT mod n cores get one extra tile
(`ttnn/.../eltwise/unary_ng/device/unary_ng_program_factory.cpp:422,431`). This gives 512 tiles per core on n300,
and 297/298 on p100a.

### 2.1 Unary SFPU: abs, exp, gelu, log, reciprocal, relu, sigmoid, silu, sqrt, square, tanh
* Dispatch is unary_ng (`unary_ng_program_factory.cpp`).
* Compute kernel `ttnn/.../eltwise/unary_ng/device/kernels/compute/eltwise_sfpu.cpp:28-47`, per tile:
  `tile_regs_acquire`, `copy_tile` (1 unpack), `SFPU_OP_CHAIN_0` (one op), `pack_tile`, release.
  That is 1 sync, 1 unpack, 1 op and 1 pack per tile. It matches the paper's SFPU micro-kernel pattern
  (n_u = 1, alpha_u = alpha_p = 1).
* Reader: 1 tile per DRAM read (B_r = 1). Writer: 1 tile per write.
* Exact mode was requested for each op:
  * gelu: the exact op, which maps to the `sfpu:gelu_acc` parameter.
  * sigmoid: the accurate default.
  * Others: one SFPU op each.
* Counts: N_sync = N_unpack = N_op = N_pack = 32768. Q_r = Q_w = 64 MiB.
* E = 33.55 M el x (e_unpack + e_op + e_pack) + 64 MiB (eps_r + eps_w). Example: n300 abs gives
  2.920 + 6.483 = **9.403 mJ**.

### 2.2 typecast_u16
* `ttnn/.../copy/typecast` uses the same unary pattern. The op is `sfpu:tc_bf16_u16`.
* A uint16 output tile is also 2048 B. Same counts as 2.1.

### 2.3 add, subtract (binary_ng FPU, no broadcast)
* `ttnn/.../eltwise/binary/binary.cpp:429` (`is_legacy_only`) returns false for these tensors, so binary_ng is used.
* Compute: `binary_ng/device/kernels/compute/eltwise_binary_no_bcast.cpp:30-55`. Per tile: 1 sync, `add_tiles`
  (FPU, operand unpack inside e_op, n_u = 0), 1 pack.
* Reader reads a and b tiles one per barrier. Q_r = 128 MiB, Q_w = 64 MiB.

### 2.4 multiply: SFPU path. **FLAG**
* `binary_ng/device/binary_ng_device_operation.cpp:16-30` (`is_binary_sfpu_op`): for MUL it returns
  `!fast_and_approximate_mode || ...`. The default is false, so **bf16 multiply runs on the SFPU**. This changed in
  commit 263c223fa4 (30 Jan 2026) and is version dependent.
* Kernel `eltwise_binary_sfpu_no_bcast.cpp:45-62`: 2 x `copy_tile` (lhs and rhs to DEST, i.e. 2 unpacks), then
  `BINARY_SFPU_OP` = `mul_binary_tile`, then 1 pack.
* **No paper parameter exists for the SFPU binary multiply.** `mul_binary_tile` does multiply, RNE rounding and a
  zero fix-up, so it is heavier than `square`. `sfpu:square` is used as a proxy, so this is likely a lower bound.
* Counts: N_unpack = 2 NT, N_op(square) = NT, N_pack = NT.
* Alternative (FPU `fpu:mul`, no copy unpacks; applies to a pre-Jan-2026 tt-metal):
  * n300: multiply 13.65, mul_row 15.60, mul_col 10.55, mul_scal 10.54 mJ.
  * p100a: 6.34 / 6.84 / 4.60 / 4.59 mJ.

### 2.5 add_row/mul_row, add_col/mul_col, add_scal/mul_scal (binary_ng broadcast, bf16 = LLK bcast path)
* `binary_ng/device/binary_ng_utils.cpp:41-69` selects the kernels and which input is broadcast.
* Compute: `kernels_ng/compute/eltwise_binary_row_col_bcast.cpp:57-68` (FPU) and
  `kernels_ng/compute/eltwise_binary_sfpu_row_bcast.cpp:74-85` (SFPU mul).
* **ROW_B**, per output tile:
  1. `unary_bcast<ROW>` of the b tile into an intermediate CB: 1 sync, 1 unpack, 1 pack, no op energy (GAP 5).
  2. The plain binary op (`fpu:add`, or the SFPU mul as in 2.4) and its pack: 1 sync, 1 pack.
  The reader (`reader_interleaved_row_bcast.cpp`) re-reads the b tile from DRAM for every output tile, so Q_r = 2 NT tiles.
* **COL_B**: one b tile read and one `unary_bcast<COL>` per (core, tile-row) segment of the core's contiguous range.
  The number of segments S is computed exactly from the split (`row_segments`): n300 S = 128, p100a S = 237.
  Per output tile: 1 sync, op, 1 pack.
* **SCALAR_B**: one b read and one `unary_bcast<SCALAR>` per core (S = n).
* The op after the broadcast fill is the plain binary op (`fpu:add` or SFPU mul), not the paper's `badd_*` kernels,
  because the broadcast is materialised first.

### 2.6 sum_row (reduce W, SUM). **FLAG** (via matmul)
* Default compute config: `ttnn/.../reduction/generic/generic_reductions.cpp:483-490`. fp32_dest_acc = **true**,
  math fidelity **HiFi3 on Wormhole, HiFi4 on Blackhole**.
* `reduction/generic/device/reduce_op.cpp:33` defines `REDUCE_ROW_SUM_VIA_MM` for SUM over W.
  `kernels/compute/reduce_w.cpp:7-42` then uses `matmul_tiles(input, scaler)` instead of `reduce_tile`.
* Each input tile is one tile product with u = 2, the same as the paper's matmul_tiles micro-kernel.
  This gives E_product = 32^3 e_MAC(fid), with no unpack correction.
* Rows are split over cores (`reduce_op_multi_core_w_program_factory.cpp`, split_work over Ht = 128 rows).
  Per row: 1 sync (acquire spans the Wt-tile accumulation), Wt products, 1 pack.
* Counts: N_products = 32768, N_pack = N_sync = 128. Q_r = 64 MiB, Q_w = 128 tiles.
* Alternative with `fpu:rsum_row` per input tile: n300 7.60, p100a 3.35 mJ.

### 2.7 max_row (reduce W, MAX)
* `reduce_w.cpp` uses `reduce_tile<MAX, REDUCE_ROW>` and the `fpu:rmax_row` parameter.
* e_op is charged per input element, e_pack per output tile (GAP 7). Same row split and data volume as 2.6.

### 2.8 sum_col (reduce H, SUM)
* `reduce_op_multi_core_h_program_factory.cpp:47`: `chunk_size = get_dest_reg_count(cfg)` for interleaved input.
  With fp32_dest_acc and half-sync this is 16/2/2 = **4 columns per acquire**.
* Columns (Wt = 256) are split over cores. Per core: ceil(cols/4) chunks x (one sync per chunk); 128 `reduce_tile<SUM, COL>`
  per column (`fpu:rsum_col`); 1 pack per column.
* Counts: N_sync = 64 (n300) or 110 (p100a), N_op = 32768, N_pack = 256.

### 2.9 transpose (WH, interleaved)
* `data_movement/transpose/device/transpose_device_operation.cpp:55` selects `TransposeWHProgramFactory`.
* Compute is `transpose_wh_tile` on 1 tile per sync (`fpu:transpose`) plus 1 pack. Q_r = Q_w = 64 MiB.

### 2.10 matmul (auto config, 2D multicast). **FLAG** (p100a L1 fit)
* No program config is given. `matmul/device/config/matmul_program_config.cpp` (`create_simple_matmul_program_config`)
  picks `MatmulMultiCoreReuseMultiCastProgramConfig` on the full grid.
* `get_multi_dim_per_core_factor` (`matmul_program_config.cpp:73,264`) picks the out_block (L1 budget
  1572864 - MEM_MAP_END; MEM_MAP_END computed as 33056 B for WH and 40448 B for BH).
* **n300 8x8:**
  * per_core_M = 16, per_core_N = 32, in0_block_w = 4 (8 K blocks).
  * out_block 8x16, so 2x2 output blocks per core. Subblock 4x2.
* **p100a 11x10:**
  * per_core_M = ceil(128/10) = 13, per_core_N = ceil(256/11) = 24. in0_block_w = 1 because 32 mod 11 != 0
    (32 K blocks).
  * out_block = per_core (13x24): it fits, 1429504 B < 1461760 B (margin about 32 KB). Subblock 1x8.
  * Padded tiles are computed: 110 x 312 = 34320 output tiles vs 32768 valid (+4.7 %, GAP 12).
* Compute: `matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` uses `matmul_block`
  per subblock.
  * The unpacker (`tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_unpack_AB_matmul.h:30-34`,
    `reuse_a = ct_dim >= rt_dim`) unpacks rt(1+ct) tiles if reuse_a, else ct(1+rt), per ct x rt products.
  * This gives u = 10/8 = **1.25** on n300 (4x2) and 9/8 = **1.125** on p100a (1x8).
  * The paper's matmul_tiles has u = 2, so E_product = 32^3 e_MAC - (2-u) 1024 e_unpack (GAP 3).
* packer_l1_acc is off (`:261,341-345`). Every K block packs the partial result, and every block after the first
  reloads it (`reload_from_cb_to_dst`, `:84,289`). The reload is charged as 1 e_unpack per tile.
  * N_pack = tiles x nblk. N_unpack = tiles x (nblk-1). N_sync = out_blocks x nblk x subblocks.
* Data:
  * The in0 sender (column 0 of each row) reads its rows of A from DRAM for every output-block column (ob_x times)
    and multicasts to nbx-1 cores.
  * The in1 sender (row 0) reads B for every output-block row (ob_y times) and multicasts to nby-1 cores.
  * The output (valid tiles only) is written once.
  * Q_mc = deliveries = (nbx-1) x in0 tiles sent + (nby-1) x in1 tiles sent.
  * n300: Q_r = 48 MiB, Q_mc = 336 MiB, Q_w = 64 MiB. p100a: Q_r = 24 MiB, Q_mc = 229.75 MiB, Q_w = 64 MiB.
* Uncorrected (u = 2) alternative: n300 247.2, p100a 106.1 mJ.

## 3. Set N (Edyn and T for one call, 56 cores; matmul 16 cores)

N = 256 output tiles per core (except the reductions: 8 or 4 output tiles per core).

### 3.1 bc_add_row / bc_mul_row (`BcastOpDim.H`, sharded a)
* `data_movement/bcast/device/bcast_device_operation.cpp:31` selects `BcastShardedHOptimisedProgramFactory`
  for a sharded input. Kernels: `bcast_sharded_h_optimised_program_factory.cpp:121,129`
  (`reader_bcast_h_sharded_optimised.cpp`, `compute/bcast_h_sharded_optimised.cpp`).
* a is read in place from the shard (sh: no movement) and the output is the sharded CB, so there is no writer.
* The reader fetches this core's Wt = 4 b tiles from DRAM in one batch (B_r = 4).
* Compute: blocks of h_blk = 8 rows x 4 columns, giving N_sync = 64/8 x 4 = 32 per core.
  It calls `add/mul_tiles_bcast_rows`, so `fpu:badd_row` / `fpu:bmul_row` are used directly (the paper's
  micro-kernel), with 1 pack per tile.
* t_r = (4/256) tau_r(4,NoC0,56), t_w = 0, k = 1.
  t_comp = (32/256) t_sync + max(t_unpack, t_op, t_pack).

### 3.2 bc_add_scal / bc_mul_scal (`HW`)
* `bcast_device_operation.cpp:45` selects `BcastMultiCoreHWProgramFactory`. In and out are sharded, so a and the output
  are on the sh path. Kernels: `bcast_multi_core_hw_program_factory.cpp:134-150`.
* One b tile is read per core (B = 1). Compute `bcast_hw.cpp`: 1 sync per tile, `fpu:badd_scal` / `fpu:bmul_scal`,
  1 pack.

### 3.3 bc_add_col / bc_mul_col (`W`, DRAM interleaved)
* `bcast_device_operation.cpp:42` selects `BcastMultiCoreWProgramFactory` (`bcast_multi_core_w_program_factory.cpp:99,106`).
* Wt = 224 columns are split as 4 per core, with Ht = 64.
* The reader (`reader_bcast_w_interleaved_input_cols_partitioned.cpp`) reads 256 a tiles and 64 b tiles per core
  at B_r = 1. The writer writes 256 tiles at B_w = 1.
* Per tile: 1 sync, `fpu:badd_col` / `fpu:bmul_col`, 1 pack.
* t_r = (320/256) tau_r(1,NoC0,56) and t_w = tau_w(1,NoC1,56).
  k_copy is interpolated at N_r/N_w = 1.25 (GAP 11): n300 1.439, p100a 1.330. The data path dominates.

### 3.4 sum_row / max_row (reduce W, height-sharded, HiFi4, fp32_dest_acc = 0). **FLAG** (c2c, hop choice)
* `ReduceMultiCoreW` is used. Its reader goes through a TensorAccessor even for a sharded input, so the 8 x 32 input
  tiles per core are fetched over the NoC from L1 (c2c path). Output tiles are written the same way (c2c).
* Compute: sum_row uses matmul_tiles (u = 2, `mac:HiFi4`, `opf_matmulHiFi4` as t_inner). max_row uses
  `reduce_tile` MAX ROW (`fpu:rmax_row`, `opf_rmax_row`). Per row: 1 sync, 1 pack.
* Q_c2c = (14336 + 448) tiles. N_out = 8 per core.
* **Reader** `ttnn/.../reduction/generic/device/kernels/dataflow/reader_unary_reduce_universal_start_id.cpp:40-45`: one `async_read` then
  `async_read_barrier` per tile, so **B = 1**. It is created with `ReaderDataMovementConfig`
  (`reduce_op_multi_core_w_program_factory.cpp:106-111`), so **NoC0** (`kernel_types.hpp:126-130`).
* **Writer** `eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp:38-45`: one `async_write` then
  `async_writes_flushed` per tile, so **B = 1**. `WriterDataMovementConfig` gives **NoC1** (`kernel_types.hpp:133-137`).
* **Hop distance.** Work is assigned in column-major core order: `grid_to_cores(..., row_wise=false)`
  (`reduce_op_multi_core_w_program_factory.cpp:169`, `tt_metal/common/work_split.cpp:505-507`).
  * Work core i = (i/7, i%7) reduces tile rows 8i..8i+7.
  * The height shards (ROW_MAJOR orientation, the default) put shard i on core (i%8, i/8). The output shards are placed
    the same way.
  * The logical Manhattan distance between the two cores is 0..12 hops: mean 4.4, median 4, two cores local.
  * Uniform choice: use the measured hop nearest to the mean, **hop = 3** (`p.tau_c2c_variants`). This scales the
    B = 1 curve by variant(3,noc)/variant(1,0).
* t_r = 32 tau_c2c(1, hop 3, NoC0) = 32 x 439.1 (n300) / 32 x 237.3 (p100a) ns.
  t_w = tau_c2c(1, hop 3, NoC1) = 463.4 / 399.7 ns. k = 1, because there is no DRAM access.
* Data-path bound: T_kernel = 0.1124 ms (n300) and 0.0608 ms (p100a); with t_call, 0.1205 and 0.0686 ms.
  Old proxy values (tau_mc(1,1)): T = 0.0866 / 0.0736 ms.
* Sensitivity to the hop choice (T with t_call):
  * hop 1: n300 0.0704, p100a 0.0619 ms.
  * hop 7: n300 0.0700, p100a 0.0809 ms.
  * The n300 variants are not monotonic in hop: hop 3 is 1.80x hop 1, hop 7 is 0.99x.
  Compute-only T: sum_row 0.0178 / 0.0129 ms, max_row 0.0291 / 0.0210 ms.
* sum_row alternative with `fpu:rsum_row`: n300 2.38, p100a 0.84 mJ.

### 3.5 sum_col (reduce H, width-sharded)
* `reduce_op_multi_core_h_program_factory.cpp:47`: `chunk_size = 1` for width sharding.
* Each core reduces its 4 columns of 64 tiles. The reader self-reads the local shard over the NoC; this is counted as
  c2c (GAP 9). The output goes straight to the sharded output CB, so there is no writer.
* Counts: N_sync = 4 per core, `fpu:rsum_col` per input tile, 1 pack per column.
* **Reader** `ttnn/.../reduction/generic/device/kernels/dataflow/reader_unary_transpose_wh_interleaved_input_cols_partitioned_sharded.cpp:39-58`:
  its source is the core's own NoC coordinates (`my_x/my_y`), so these are local self-reads. One `async_read` +
  `async_read_barrier` per tile, so **B = 1**. `ReaderDataMovementConfig`
  (`reduce_op_multi_core_h_program_factory.cpp:148-153`) gives **NoC0**.
* Hop 0 was not measured, so the nearest measured configuration is used: **tau_c2c(1, hop = 1, NoC0)** =
  243.6 (n300) / 211.2 (p100a) ns.
* T: data-path bound with t_r = 64 tau_c2c. T_kernel = 0.0624 / 0.0541 ms; with t_call, 0.0704 / 0.0619 ms.
  Old proxy values: 0.0866 / 0.0736 ms.
* Compute-only T: 0.0219 (n300) / 0.0159 (p100a) ms.

### 3.6 transpose (WH, height-sharded)
* `transpose_device_operation.cpp:53` selects `TransposeWHShardedProgramFactory`. In and out are sharded, so there is no
  data movement. Per tile: 1 sync, `fpu:transpose`, 1 pack. T is set by t_comp.

### 3.7 matmul_LoFi/HiFi2/HiFi3/HiFi4 (given config, 4x4)
* Config: per_core 16x16, in0_block_w = 4, giving nblk = 16. Subblock 2x4: ct = 4 >= rt = 2, so the unpack count is
  2 x 5 = 10 per 8 products, **u = 1.25**. out_block = per_core (1 block). 16 cores, 256 output tiles each.
* Counts:
  * N_products = 64^3 = 262144.
  * N_pack = 256 x 16 x 16 = 65536.
  * N_unpack (reloads) = 256 x 16 x 15.
  * N_sync = 16 K blocks x 32 subblocks = 512 per core (8192 total).
* Data:
  * Q_r: each in0 and in1 sender reads 16 MiB in total.
  * Q_mc = 3 x 8 MiB + 3 x 8 MiB = 48 MiB of deliveries.
  * Q_w = 8 MiB.
* t_comp = (512/256) t_sync + max(15 t_unpack, 64 t_inner(FID), 16 t_pack). This is math bound in all cases.
* Data time of the busiest core (0,0), per output tile:
  * RISCV_1 (in0 reader, NoC1 per `kernel_types.hpp:126-133`): 4 x [tau_r(B=64,NoC1,n=4) + tau_mc(3, 64)].
  * RISCV_0 (in1 reader, NoC0, plus the writer): 4 x [tau_r(64,NoC0,4) + tau_mc(3,64)] + tau_w(8,NoC0,16).
  * tau() clamps B at 32 and tau_mc clamps k at 7.
  * k_copy is taken at N_r/N_w = 8, clamped to the 2:1 value at n = 16.
  * On both boards this is well below t_comp, so T = 256 x 64 t_inner + small terms.
* Alternative alpha_u that counts the operand unpacks (u x K + reloads = 95 per output tile):
  * n300: unchanged.
  * p100a LoFi/HiFi2/HiFi3: T rises to 0.672 ms (unpack bound). HiFi4 is unchanged.

## 4. Results

| board | set | kernel | cores | tiles/core | N_sync | N_unpack | N_pack | N_op | N_MAC | MB r | MB w | MB mc | E_comp | E_move | **E_dyn mJ** | T ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n300 | B | abs | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 2.920 | 6.483 | **9.403** |  |
| n300 | B | add | 64 | 512 | 32768 | 0 | 32768 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 2.623 | 9.610 | **12.233** |  |
| n300 | B | add_col | 64 | 512 | 32896 | 128 | 32896 | 32768 | 0 | 64.25 | 64.00 | 0.00 | 2.631 | 6.495 | **9.126** |  |
| n300 | B | add_row | 64 | 512 | 65536 | 32768 | 65536 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 4.570 | 9.610 | **14.180** |  |
| n300 | B | add_scal | 64 | 512 | 32832 | 64 | 32832 | 32768 | 0 | 64.12 | 64.00 | 0.00 | 2.627 | 6.489 | **9.116** |  |
| n300 | B | exp | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 7.337 | 6.483 | **13.819** |  |
| n300 | B | gelu | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 22.292 | 6.483 | **28.775** |  |
| n300 | B | log | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 6.850 | 6.483 | **13.333** |  |
| n300 | B | matmul | 64 | 512 | 32768 | 229376 | 262144 | 1048576 | 3.44e+10 | 48.00 | 64.00 | 336.00 | 213.291 | 8.826 | **222.117** |  |
| n300 | B | max_row | 64 | 2 | 128 | 0 | 128 | 32768 | 0 | 64.00 | 0.25 | 0.00 | 1.436 | 3.140 | **4.577** |  |
| n300 | B | mul_col | 64 | 512 | 32896 | 65664 | 32896 | 32768 | 0 | 64.25 | 64.00 | 0.00 | 4.582 | 6.495 | **11.077** |  |
| n300 | B | mul_row | 64 | 512 | 65536 | 98304 | 65536 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 6.521 | 9.610 | **16.131** |  |
| n300 | B | mul_scal | 64 | 512 | 32832 | 65600 | 32832 | 32768 | 0 | 64.12 | 64.00 | 0.00 | 4.578 | 6.489 | **11.067** |  |
| n300 | B | multiply | 64 | 512 | 32768 | 65536 | 32768 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 4.574 | 9.610 | **14.184** |  |
| n300 | B | reciprocal | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 6.126 | 6.483 | **12.608** |  |
| n300 | B | relu | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 3.144 | 6.483 | **9.627** |  |
| n300 | B | sigmoid | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 12.558 | 6.483 | **19.041** |  |
| n300 | B | silu | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 13.113 | 6.483 | **19.596** |  |
| n300 | B | sqrt | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 9.456 | 6.483 | **15.939** |  |
| n300 | B | square | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 3.529 | 6.483 | **10.012** |  |
| n300 | B | subtract | 64 | 512 | 32768 | 0 | 32768 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 2.646 | 9.610 | **12.256** |  |
| n300 | B | sum_col | 64 | 4 | 64 | 0 | 256 | 32768 | 0 | 64.00 | 0.50 | 0.00 | 1.865 | 3.153 | **5.018** |  |
| n300 | B | sum_row | 64 | 2 | 128 | 0 | 128 | 32768 | 1.07e+09 | 64.00 | 0.25 | 0.00 | 5.792 | 3.140 | **8.932** |  |
| n300 | B | tanh | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 5.775 | 6.483 | **12.257** |  |
| n300 | B | transpose | 64 | 512 | 32768 | 0 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 1.915 | 6.483 | **8.397** |  |
| n300 | B | typecast_u16 | 64 | 512 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 2.345 | 6.483 | **8.827** |  |
| n300 | N | bc_add_col | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 35.00 | 28.00 | 0.00 | 1.065 | 3.178 | **4.243** | 0.3073 |
| n300 | N | bc_add_row | 56 | 256 | 1792 | 0 | 14336 | 14336 | 0 | 0.44 | 0.00 | 0.00 | 1.101 | 0.021 | **1.123** | 0.0263 |
| n300 | N | bc_add_scal | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 0.11 | 0.00 | 0.00 | 0.903 | 0.005 | **0.908** | 0.0301 |
| n300 | N | bc_mul_col | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 35.00 | 28.00 | 0.00 | 1.660 | 3.178 | **4.838** | 0.3073 |
| n300 | N | bc_mul_row | 56 | 256 | 1792 | 0 | 14336 | 14336 | 0 | 0.44 | 0.00 | 0.00 | 1.579 | 0.021 | **1.601** | 0.0303 |
| n300 | N | bc_mul_scal | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 0.11 | 0.00 | 0.00 | 1.437 | 0.005 | **1.442** | 0.0353 |
| n300 | N | matmul_LoFi | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 19.991 | 1.648 | **21.638** | 1.1331 |
| n300 | N | matmul_HiFi2 | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 33.341 | 1.648 | **34.989** | 1.1345 |
| n300 | N | matmul_HiFi3 | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 43.801 | 1.648 | **45.449** | 1.1313 |
| n300 | N | matmul_HiFi4 | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 53.453 | 1.648 | **55.101** | 1.1458 |
| n300 | N | max_row | 56 | 8 | 448 | 0 | 448 | 14336 | 0 | 0.00 | 0.00 | 0.00 | 0.639 | 0.415 | **1.054** | 0.1205 |
| n300 | N | sum_col | 56 | 4 | 224 | 0 | 224 | 14336 | 0 | 0.00 | 0.00 | 0.00 | 0.819 | 0.402 | **1.221** | 0.0704 |
| n300 | N | sum_row | 56 | 8 | 448 | 0 | 448 | 14336 | 4.7e+08 | 0.00 | 0.00 | 0.00 | 3.073 | 0.415 | **3.487** | 0.1205 |
| n300 | N | transpose | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 0.00 | 0.00 | 0.00 | 0.838 | 0.000 | **0.838** | 0.0301 |
| p100a | B | abs | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 0.677 | 3.329 | **4.005** |  |
| p100a | B | add | 110 | 298 | 32768 | 0 | 32768 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 0.753 | 5.087 | **5.840** |  |
| p100a | B | add_col | 110 | 298 | 33005 | 237 | 33005 | 32768 | 0 | 64.46 | 64.00 | 0.00 | 0.757 | 3.341 | **4.098** |  |
| p100a | B | add_row | 110 | 298 | 65536 | 32768 | 65536 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 1.256 | 5.087 | **6.343** |  |
| p100a | B | add_scal | 110 | 298 | 32878 | 110 | 32878 | 32768 | 0 | 64.21 | 64.00 | 0.00 | 0.755 | 3.335 | **4.089** |  |
| p100a | B | exp | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 1.982 | 3.329 | **5.310** |  |
| p100a | B | gelu | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 5.850 | 3.329 | **9.179** |  |
| p100a | B | log | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 2.003 | 3.329 | **5.332** |  |
| p100a | B | matmul | 110 | 312 | 137280 | 1063920 | 1098240 | 1098240 | 3.6e+10 | 24.00 | 64.00 | 229.75 | 92.933 | 3.051 | **95.984** |  |
| p100a | B | max_row | 110 | 2 | 128 | 0 | 128 | 32768 | 0 | 64.00 | 0.25 | 0.00 | 0.510 | 1.764 | **2.275** |  |
| p100a | B | mul_col | 110 | 298 | 33005 | 65773 | 33005 | 32768 | 0 | 64.46 | 64.00 | 0.00 | 1.326 | 3.341 | **4.667** |  |
| p100a | B | mul_row | 110 | 298 | 65536 | 98304 | 65536 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 1.825 | 5.087 | **6.912** |  |
| p100a | B | mul_scal | 110 | 298 | 32878 | 65646 | 32878 | 32768 | 0 | 64.21 | 64.00 | 0.00 | 1.324 | 3.335 | **4.658** |  |
| p100a | B | multiply | 110 | 298 | 32768 | 65536 | 32768 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 1.322 | 5.087 | **6.409** |  |
| p100a | B | reciprocal | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 1.299 | 3.329 | **4.628** |  |
| p100a | B | relu | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 0.673 | 3.329 | **4.002** |  |
| p100a | B | sigmoid | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 2.910 | 3.329 | **6.238** |  |
| p100a | B | silu | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 2.978 | 3.329 | **6.307** |  |
| p100a | B | sqrt | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 2.371 | 3.329 | **5.699** |  |
| p100a | B | square | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 0.978 | 3.329 | **4.307** |  |
| p100a | B | subtract | 110 | 298 | 32768 | 0 | 32768 | 32768 | 0 | 128.00 | 64.00 | 0.00 | 0.743 | 5.087 | **5.830** |  |
| p100a | B | sum_col | 110 | 3 | 110 | 0 | 256 | 32768 | 0 | 64.00 | 0.50 | 0.00 | 0.625 | 1.771 | **2.396** |  |
| p100a | B | sum_row | 110 | 2 | 128 | 0 | 128 | 32768 | 1.07e+09 | 64.00 | 0.25 | 0.00 | 2.582 | 1.764 | **4.346** |  |
| p100a | B | tanh | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 1.559 | 3.329 | **4.888** |  |
| p100a | B | transpose | 110 | 298 | 32768 | 0 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 0.511 | 3.329 | **3.840** |  |
| p100a | B | typecast_u16 | 110 | 298 | 32768 | 32768 | 32768 | 32768 | 0 | 64.00 | 64.00 | 0.00 | 0.709 | 3.329 | **4.037** |  |
| p100a | N | bc_add_col | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 35.00 | 28.00 | 0.00 | 0.301 | 1.649 | **1.950** | 0.1902 |
| p100a | N | bc_add_row | 56 | 256 | 1792 | 0 | 14336 | 14336 | 0 | 0.44 | 0.00 | 0.00 | 0.315 | 0.012 | **0.327** | 0.0179 |
| p100a | N | bc_add_scal | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 0.11 | 0.00 | 0.00 | 0.262 | 0.003 | **0.265** | 0.0210 |
| p100a | N | bc_mul_col | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 35.00 | 28.00 | 0.00 | 0.503 | 1.649 | **2.152** | 0.1902 |
| p100a | N | bc_mul_row | 56 | 256 | 1792 | 0 | 14336 | 14336 | 0 | 0.44 | 0.00 | 0.00 | 0.471 | 0.012 | **0.483** | 0.0240 |
| p100a | N | bc_mul_scal | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 0.11 | 0.00 | 0.00 | 0.427 | 0.003 | **0.430** | 0.0273 |
| p100a | N | matmul_LoFi | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 7.141 | 0.807 | **7.948** | 0.4534 |
| p100a | N | matmul_HiFi2 | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 11.774 | 0.807 | **12.582** | 0.4536 |
| p100a | N | matmul_HiFi3 | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 15.669 | 0.807 | **16.476** | 0.6370 |
| p100a | N | matmul_HiFi4 | 16 | 256 | 8192 | 61440 | 65536 | 262144 | 8.59e+09 | 16.00 | 8.00 | 48.00 | 19.551 | 0.807 | **20.358** | 0.8334 |
| p100a | N | max_row | 56 | 8 | 448 | 0 | 448 | 14336 | 0 | 0.00 | 0.00 | 0.00 | 0.225 | 0.141 | **0.367** | 0.0686 |
| p100a | N | sum_col | 56 | 4 | 224 | 0 | 224 | 14336 | 0 | 0.00 | 0.00 | 0.00 | 0.274 | 0.137 | **0.411** | 0.0619 |
| p100a | N | sum_row | 56 | 8 | 448 | 0 | 448 | 14336 | 4.7e+08 | 0.00 | 0.00 | 0.00 | 1.132 | 0.141 | **1.273** | 0.0686 |
| p100a | N | transpose | 56 | 256 | 14336 | 0 | 14336 | 14336 | 0 | 0.00 | 0.00 | 0.00 | 0.224 | 0.000 | **0.224** | 0.0210 |

T without t_call (set N, ms): subtract 0.00806 (n300) or 0.00785 (p100a) from every T above.

## 5. GAPS (choices where the paper is silent; applied uniformly)

1. **SFPU binary multiply has no parameter.** bf16 `ttnn.multiply`, including the broadcast forms, runs on the SFPU in
   this tt-metal. `sfpu:square` is the e_op proxy, plus 2 copy unpacks. The FPU alternative is given in 2.4.
   *Flagged: multiply, mul_row, mul_col, mul_scal (both boards).*
2. **Row-sum via matmul.** TT-NN computes SUM over W with `matmul_tiles` against a scaler tile, so `mac:<fid>` and
   t_inner are used, not `fpu:rsum_row`. *Flagged: sum_row (B and N).* The alternative is given in 2.6 and 3.4.
3. **matmul_block unpack reuse.** The paper's e_MAC includes u = 2 operand unpacks per tile product. TT-NN's
   `matmul_block` unpacks u = 1.25 (n300 B, set N) or 1.125 (p100a B). The correction subtracted is
   (2-u) x 1024 x e_unpack per product. Uncorrected values are in 2.10 and 3.7. t_inner is NOT corrected (GAP 14).
4. **Spill/reload** when packer_l1_acc is off: each reload is 1 e_unpack per tile, and each K block packs once.
5. **unary_bcast / bcast fill** = e_unpack + e_pack with no op energy (no parameter for the LLK broadcast datacopy).
6. **copy_tile** (including UnpackToDestFp32 in SFPU binary) = e_unpack per tile.
7. **Reduce:** e_op is charged per input element, e_pack per output element (paper parameters are per input tile).
8. **Data format and fidelity differ from the micro-kernels.**
   * Set B reductions run fp32_dest_acc = 1 with HiFi3 (n300) or HiFi4 (p100a). Their e_op is taken unchanged.
   * The default set B matmul is HiFi4 bf16. HiFi4 e_MAC is used.
9. **c2c (sharded tensor read or written over the NoC by TensorAccessor, including local self-reads)** is charged
   eps_c2c. The time is p.tau_c2c(B, hop, noc) (paper Fig. dataMovementTime f), with B and NoC read from the kernel
   source as for DRAM paths (B = 1 everywhere here; reader NoC0, writer NoC1).
   * The hop distance is the open choice. For reduce W, the measured hop nearest to the mean logical Manhattan distance
     (4.4) between each work core and the core that holds its shard is used: hop = 3. This ignores the NoC routing
     direction and the physical (harvested) coordinates.
   * For local self-reads (sum_col), hop = 1, the nearest measured configuration, is used.
   * The hop variants were measured only at B = 4 on 14 cores and are applied as ratios to the 56-core B = 1 value.
   * T of sum_row, max_row and sum_col (set N) is bound by this path. Hop sensitivity and compute-only T are given in
     3.4 and 3.5. *Flagged.*
   * (An earlier version used the proxy tau_mc(1,1), because tau_c2c was not exposed; energy is unaffected.)
10. **t_call** (params.py) is added to T_pred. The model's T (`eq:T`) is the kernel time only.
11. **k_copy at N_r/N_w other than 1 or 2:** linear interpolation between kcopy(n) (1:1) and kcopy21 (2:1,
    interpolated in n), clamped to [1:1, 2:1]. The tau argument n is the number of cores issuing that transfer.
12. **Padded tiles** in the p100a set B matmul (13x24 per core on 10x11 cores) are counted as computed; DRAM traffic
    counts only valid tiles.
13. **alpha_u / alpha_p** = unpack passes / packs per output tile.
    * Matmul: operand unpacks are inside t_inner, so alpha_u counts only reloads.
    * Reductions: alpha_u = input tiles per output tile. This is irrelevant here because t_math dominates.
14. t_inner of the paper's matmul_tiles micro-kernel is applied unchanged to matmul_block.
15. **E_sync = 0**, because eps_sync = 0 in params.py.
16. `tiles_per_core_max` = output tiles of the busiest core. For reductions that is rows or columns per core.
17. Unexplained params.py keys ("step", "unpack+pack", "unpack+pack, |N(0,1)|") are not used. The paper's
    e_unpack + e_pack are used.

## 6. Version dependences (commit 1dca802d33)

* bf16 MUL goes to the SFPU by default (`is_binary_sfpu_op`, since 263c223fa4, Jan 2026). Older versions use the FPU
  (see 2.4).
* binary_ng vs legacy binary, and unary_ng vs legacy unary: the dispatch decides the kernel pattern (e.g. the
  broadcast-fill step).
* p100a set B matmul: whether out_block = per_core (13x24) fits L1 depends on MEM_MAP_END. The margin is about 32 KB.
  A smaller budget would split the out_block and change the in0/in1 re-read counts.
* The reduce defaults (HiFi3 on WH because of bug #38306, fp32_dest_acc = 1) are in `generic_reductions.cpp:483-490`.

## 7. Forbidden material

No file under `EnergyModel/data/`, no file with a forbidden name fragment, no `.md` in `validacija/` outside this folder,
no TensRadCasopis.tex, nothing under `~/.claude/`, and no `ttnn_op_run.py.bak_*` was opened. params.py was used only
through its interface. Its imported modules and the files it loads were not opened. No measurement was seen.
(An auto-injected memory index in the session context mentions that validation exists. It was ignored and contains no
values used here.)
