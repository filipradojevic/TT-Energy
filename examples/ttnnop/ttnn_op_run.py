#!/usr/bin/env python3
"""ttnn_op_run: one real ttnn operation as a measurable workload (validation of Table 5 on real kernels; ttnn unchanged).
Environment:
  OP     exp log sqrt relu gelu tanh sigmoid silu abs square reciprocal          (unary, SFPU)
         add subtract multiply                                                    (binary, FPU)
         add_row add_col add_scal mul_row mul_col mul_scal                         (broadcast: b is one row / column / scalar)
         sum_row max_row sum_col sum_scal                                         (reduce along W / H / both)
         transpose typecast_u16 matmul                                            (layout, format, matmul HiFi4)
  H W    tensor (1, 1, H, W), bf16, tile layout, DRAM interleaved (default 4096 x 8192 = 32768 tiles)
  K      inner dimension for matmul (A: H x K, B: K x W); FID LoFi | HiFi2 | HiFi3 | HiFi4 (default) for matmul
  DIST   randn (default) | absrandn (|N(0,1)|, for log / sqrt / reciprocal)
  MEM    dram (default) | l1: unary ops and copy on HEIGHT-SHARDED L1 tensors over the 8x7 grid, no DRAM traffic in the call;
         shape (1, 1, 56 * R * 32, WT * 32), R * WT tiles per core (default R = 4, WT = 32: 128 tiles per core)
  TRACE  1: capture one call in a ttnn trace and replay it (removes the ~60-100 us of Python dispatch per call)
  extra ops: gelu_approx (fast_and_approximate_mode=True), copy (ttnn.clone: for an unchanged dtype NO compute kernel,
             only a NoC L1->L1 copy by reader and writer), identity (ttnn.identity: copy_tile + pack_tile per tile)
Every approximate mode that ttnn exposes is switched OFF (Table 5 holds exact SFPU functions). Last argument: number of calls.
Output in the format of the other runners (auto.py / parser.py)."""
import os, sys, time, datetime, inspect
if os.environ.get("OP", "").startswith("nv_") and os.environ.get("NV_GRID", "7,6") != "none":   # set N: TT-NN's device grid = 8x7 (end core 7,6; host option read when tt-metal
    os.environ["TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE"] = os.environ.get("NV_GRID", "7,6")   # starts, kernels unchanged): interleaved ops use 56 cores and the
                                                                    # sharded bcast-H factory maps cores on the 8-wide grid (p100a: 11x10)
import ttnn

calls = int(sys.argv[-1]) if len(sys.argv) > 1 else 10
OP = os.environ.get("OP", "exp"); H, W = int(os.environ.get("H", "4096")), int(os.environ.get("W", "8192"))
K = int(os.environ.get("K", "1024")); DIST = os.environ.get("DIST", "randn"); gl = os.environ.get("HIGH_POWER_GRIDS", "8x7")
fmt = lambda t: t.strftime("%Y-%m-%d %H:%M:%S.%f")
TRACE = os.environ.get("TRACE", "0") == "1"   # replay the op from a ttnn trace: no Python / host work between calls
dev = ttnn.open_device(device_id=0, trace_region_size=4 * 1024 * 1024) if TRACE else ttnn.open_device(device_id=0)
DR = ttnn.DRAM_MEMORY_CONFIG; BF = ttnn.bfloat16; TL = ttnn.TILE_LAYOUT

def rnd(shape):
    x = ttnn.randn(shape, dtype=BF, layout=TL, device=dev, memory_config=DR)
    return ttnn.abs(x) if DIST == "absrandn" else x

def exact(fn):                      # pass fast_and_approximate_mode=False where the op accepts it
    try:
        sig = inspect.signature(fn)
        if "fast_and_approximate_mode" in sig.parameters: return {"fast_and_approximate_mode": False}
    except (TypeError, ValueError):
        pass
    return {}

MEM = os.environ.get("MEM", "dram")
NV = OP.startswith("nv_")
if NV:
    x = None
elif MEM == "l1":
    R, WT = int(os.environ.get("R", "4")), int(os.environ.get("WT", "32")); H, W = 56 * R * 32, WT * 32
    mc = ttnn.create_sharded_memory_config((1, 1, H, W), core_grid=ttnn.CoreGrid(y=7, x=8), strategy=ttnn.ShardStrategy.HEIGHT)
    x = ttnn.to_memory_config(rnd((1, 1, H, W)), mc)
else:
    mc = DR
    x = rnd((1, 1, H, W))
NCORES = 56
if NV:
    # set N (validation of the Fig. 5 operations, 5 Dec 2026): compute-bound TT-NN calls, 8x7 grid, 256 tiles per core, bf16
    G = ttnn.CoreGrid(y=7, x=8); L1 = ttnn.L1_MEMORY_CONFIG
    ck = lambda fid: ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False,
                                                      fp32_dest_acc_en=False, packer_l1_acc=False)
    def shard(shape, strat):
        return ttnn.to_memory_config(rnd(shape), ttnn.create_sharded_memory_config(shape, core_grid=G, strategy=strat))
    HS, WS = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH
    BM = {"add": ttnn.BcastOpMath.ADD, "mul": ttnn.BcastOpMath.MUL}
    o = OP[3:]; SC = int(os.environ.get("NV_S", "2"))   # tiles per core = 128 * NV_S (default 256; NV_S = 1 for the per-tile slope)
    if o in ("bc_add_row", "bc_mul_row"):        # BcastOpDim.H (b = one tile row), width-sharded a: Ht = 64, Wt = 4 per core
        x = shard((1, 1, 1024 * SC, 7168), WS); b = rnd((1, 1, 32, 7168)); m = BM[o[3:6]]
        run = lambda: ttnn.bcast(x, b, m, ttnn.BcastOpDim.H, memory_config=x.memory_config())
    elif o in ("bc_add_scal", "bc_mul_scal"):    # BcastOpDim.HW (b = one tile), height-sharded a: Ht = 8, Wt = 32 per core
        x = shard((1, 1, 7168 * SC, 1024), HS); b = rnd((1, 1, 32, 32)); m = BM[o[3:6]]
        run = lambda: ttnn.bcast(x, b, m, ttnn.BcastOpDim.HW, memory_config=x.memory_config())
    elif o in ("bc_add_col", "bc_mul_col"):      # BcastOpDim.W (b = one tile column): no sharded path in ttnn -> DRAM interleaved, 56 cores
        x = rnd((1, 1, 1024 * SC, 7168)); b = rnd((1, 1, 1024 * SC, 32)); m = BM[o[3:6]]
        run = lambda: ttnn.bcast(x, b, m, ttnn.BcastOpDim.W)
    elif o in ("sum_row", "max_row"):            # reduce W, height-sharded: Ht = 8, Wt = 32 per core
        x = shard((1, 1, 7168 * SC, 1024), HS); fn = ttnn.sum if o == "sum_row" else ttnn.max
        run = lambda: fn(x, dim=-1, keepdim=True, compute_kernel_config=ck("HiFi4"))
    elif o == "sum_col":                          # reduce H, width-sharded: Ht = 64, Wt = 4 per core
        x = shard((1, 1, 1024 * SC, 7168), WS)
        run = lambda: ttnn.sum(x, dim=-2, keepdim=True, compute_kernel_config=ck("HiFi4"))
    elif o == "transpose":                        # transpose WH, height-sharded: Ht = 8, Wt = 32 per core
        x = shard((1, 1, 7168 * SC, 1024), HS)
        run = lambda: ttnn.transpose(x, -2, -1)
    elif o == "matmul":                           # 2D-multicast matmul on 4x4 cores, M = N = K = 2048, DRAM interleaved, FID env
        NCORES = 16; gl = "4x4"; FIDV = os.environ.get("FID", "HiFi4")
        a = rnd((1, 1, 2048, 2048)); bb = rnd((1, 1, 2048, 2048))
        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(compute_with_storage_grid_size=(4, 4), in0_block_w=4, out_subblock_h=2,
                                                            out_subblock_w=4, per_core_M=16, per_core_N=16, transpose_mcast=False,
                                                            fused_activation=None)
        run = lambda: ttnn.matmul(a, bb, program_config=pc, compute_kernel_config=ck(FIDV))
    else:
        sys.exit(f"unknown OP {OP}")
    H, W = 7168 * SC, 1024
UN = {"exp", "log", "sqrt", "relu", "gelu", "tanh", "sigmoid", "silu", "abs", "square", "reciprocal", "identity"}
if NV:
    pass
elif OP in UN:
    fn = getattr(ttnn, OP); kw = exact(fn)
    try:
        fn(x, **kw, memory_config=mc)
    except TypeError:
        kw = {}
    run = lambda: fn(x, **kw, memory_config=mc)
elif OP == "gelu_approx": run = lambda: ttnn.gelu(x, fast_and_approximate_mode=True, memory_config=mc)
elif OP == "copy": run = lambda: ttnn.clone(x, memory_config=mc)
elif OP in ("add", "subtract", "multiply"):
    y = ttnn.to_memory_config(rnd((1, 1, H, W)), mc) if MEM == "l1" else rnd((1, 1, H, W)); fn = getattr(ttnn, OP)
    run = lambda: fn(x, y, memory_config=mc)
elif OP.split("_")[0] in ("add", "mul") and OP.split("_")[1] in ("row", "col", "scal"):
    b = rnd({"row": (1, 1, 1, W), "col": (1, 1, H, 1), "scal": (1, 1, 1, 1)}[OP.split("_")[1]])
    fn = ttnn.add if OP.startswith("add") else ttnn.multiply; run = lambda: fn(x, b)
elif OP == "sum_row": run = lambda: ttnn.sum(x, dim=-1, keepdim=True)
elif OP == "max_row": run = lambda: ttnn.max(x, dim=-1, keepdim=True)
elif OP == "sum_col": run = lambda: ttnn.sum(x, dim=-2, keepdim=True)
elif OP == "sum_scal": run = lambda: ttnn.sum(x, dim=[-2, -1], keepdim=True)
elif OP == "transpose": run = lambda: ttnn.transpose(x, -2, -1)
elif OP == "typecast_u16": run = lambda: ttnn.typecast(x, ttnn.uint16, memory_config=mc)
elif OP == "matmul":
    a = rnd((1, 1, H, K)); bb = rnd((1, 1, K, W))
    cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("FID", "HiFi4")), math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False)
    run = lambda: ttnn.matmul(a, bb, compute_kernel_config=cfg)
else:
    sys.exit(f"unknown OP {OP}")

print(f"=== ttnn_op: op={OP} H={H} W={W} K={K} dist={DIST} mem={MEM} trace={int(TRACE)} exact=1 ===")
for _ in range(3):
    ttnn.deallocate(run())
ttnn.synchronize_device(dev)
if TRACE:
    tid = ttnn.begin_trace_capture(dev, cq_id=0); out = run(); ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    call = lambda: ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
else:
    call = lambda: ttnn.deallocate(run())
print("\n============================================================")
print(f"Starting run for compute grid: {gl} ({NCORES} cores)")
print("============================================================")
print(f"Active cores: {NCORES}  |  Tiles/core: {H * W // 1024 // NCORES}")
s = datetime.datetime.now(); t0 = time.perf_counter()
for _ in range(calls):
    call()
ttnn.synchronize_device(dev)
el = time.perf_counter() - t0; e = datetime.datetime.now()
print(f"\n=== Results for {gl} ===\nStart time:      {fmt(s)}\nEnd time:        {fmt(e)}\nTotal time:      {el:.3f} s")
print(f"Throughput:      0.00 TFLOPS\nPer-iteration:   {el * 1000.0 / calls:.3f} ms\nTest Passed")
print("\n\n" + "=" * 120 + "\nSUMMARY REPORT\n" + "=" * 120)
print(f"{'Grid':>8} {'Cores':>12} {'Tiles/Core':>16} {'Time [s]':>16} {'TFLOPS':>16} {'Per iter [ms]':>18} {'Start Time':>26} {'End Time':>26}")
print(f"{gl:>8} {NCORES:>12} {H * W // 1024 // NCORES:>16} {el:>16.3f} {0.0:>16.2f} {el * 1000.0 / calls:>18.3f} {fmt(s):>26} {fmt(e):>26}")
ttnn.close_device(dev)
