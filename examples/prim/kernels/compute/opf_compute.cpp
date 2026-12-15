// SPDX-License-Identifier: Apache-2.0
// opf: cost of ONE operation on FRESH data (Eq. 13 of the paper). NR tiles of A and NR tiles of B are resident in L1
// (read once by the reader, random bf16). Every issue of the operation takes the NEXT tile of the rotation, so no
// operation ever sees the tile of the previous issue and none works on its own output.
// Per "step" (one per tile of the core's share): acquire dst, K_REP issues, release dst. No pack.
//   OP_BASE  : no operation (loop + dst acquire/release only)                   -> reference for FPU ops
//   OP_COPY  : K x copy_tile(A[i])                                                -> reference for SFPU ops
//   OP_ADD / OP_SUB / OP_MUL : K x op_tiles(A[i], B[j])  (unpack of A and B included)
//   OP_MATMUL: K x matmul_tiles(A[i], B[j]) (32x32x32 MAC each, accumulates in dst; fidelity set by the host)
//   SFPU ops : K x { copy_tile(A[i]) ; op(dst) }  -> difference to OP_COPY = the SFPU op alone, on fresh data
//   OP_BADD_{ROW,COL,SCAL} / OP_BMUL_{...}: K x add/mul_tiles_bcast(A[i], B[j]) (B broadcast along row / column / scalar)
//   OP_RSUM_{ROW,COL,SCAL} / OP_RMAX_ROW : K x reduce_tile(A[i], scaler B[j])   -> reference OP_BASE (FPU class)
//   OP_TRANSPOSE: K x transpose_tile(A[i]) (unpack with transpose + datacopy)    -> reference OP_BASE, compare to OP_COPY
//   INIT_EACH: SFPU init before every issue (ttnn eltwise_sfpu re-inits per tile) -> difference = cost of the init
//   OP_GELU = gelu_tile default (fast_and_approx = true); OP_GELU_ACC = gelu_tile<false> (exact, what ttnn.gelu uses by default)
//   OP_COPY1 / OP_COPYPACK: K x { acquire; copy_tile(A[i]); commit; wait; [pack to c_16, push, pop]; release }: one hand-off of the
//              destination register per issue; difference COPYPACK - COPY1 = pack of one tile (fresh data, validation 20. 10.)
//   OP_TC_BF16_U16 / OP_TC_U16_BF16: K x { copy_tile(A[i]) ; typecast_tile(dst) }  -> reference OP_COPY (SFPU class)
// i runs 0..NR-1 cyclically over all issues, j = i + 7 (mod NR); dst index r % 4.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_unary/typecast.h"
#ifndef K_REP
#define K_REP 1
#endif
constexpr uint32_t kRep = K_REP;
#if defined(OP_BADD_ROW) || defined(OP_BADD_COL) || defined(OP_BADD_SCAL) || defined(OP_BMUL_ROW) || defined(OP_BMUL_COL) || defined(OP_BMUL_SCAL)
#define OPF_BCAST 1
#if defined(OP_BADD_ROW) || defined(OP_BMUL_ROW)
#define BC_DIM BroadcastType::ROW
#elif defined(OP_BADD_COL) || defined(OP_BMUL_COL)
#define BC_DIM BroadcastType::COL
#else
#define BC_DIM BroadcastType::SCALAR
#endif
#if defined(OP_BADD_ROW) || defined(OP_BADD_COL) || defined(OP_BADD_SCAL)
#define BC_OP EltwiseBinaryType::ELWADD
#define BC_TILES add_tiles_bcast<BC_DIM>
#else
#define BC_OP EltwiseBinaryType::ELWMUL
#define BC_TILES mul_tiles_bcast<BC_DIM>
#endif
#endif
#if defined(OP_RSUM_ROW) || defined(OP_RSUM_COL) || defined(OP_RSUM_SCAL) || defined(OP_RMAX_ROW)
#define OPF_REDUCE 1
#if defined(OP_RMAX_ROW)
#define RD_TYPE PoolType::MAX
#else
#define RD_TYPE PoolType::SUM
#endif
#if defined(OP_RSUM_COL)
#define RD_DIM ReduceDim::REDUCE_COL
#elif defined(OP_RSUM_SCAL)
#define RD_DIM ReduceDim::REDUCE_SCALAR
#else
#define RD_DIM ReduceDim::REDUCE_ROW
#endif
#endif
#if defined(OP_ADD) || defined(OP_SUB) || defined(OP_MUL) || defined(OP_MATMUL) || defined(OPF_BCAST) || defined(OPF_REDUCE)
#define OPF_BINARY 1
#endif
#if defined(OP_TC_BF16_U16)
#define TC_IN static_cast<uint32_t>(DataFormat::Float16_b)
#define TC_OUT static_cast<uint32_t>(DataFormat::UInt16)
#elif defined(OP_TC_U16_BF16)
#define TC_IN static_cast<uint32_t>(DataFormat::UInt16)
#define TC_OUT static_cast<uint32_t>(DataFormat::Float16_b)
#endif
#if defined(OP_RELU)
#define SFPU_INIT() relu_tile_init()
#define SFPU_OP(d) relu_tile(d)
#elif defined(OP_SQRT)
#define SFPU_INIT() sqrt_tile_init()
#define SFPU_OP(d) sqrt_tile(d)
#elif defined(OP_RECIP)
#define SFPU_INIT() recip_tile_init()
#define SFPU_OP(d) recip_tile(d)
#elif defined(OP_TANH)
#define SFPU_INIT() tanh_tile_init()
#define SFPU_OP(d) tanh_tile(d)
#elif defined(OP_LOG)
#define SFPU_INIT() log_tile_init()
#define SFPU_OP(d) log_tile(d)
#elif defined(OP_SQUARE)
#define SFPU_INIT() square_tile_init()
#define SFPU_OP(d) square_tile(d)
#elif defined(OP_ABS)
#define SFPU_INIT() abs_tile_init()
#define SFPU_OP(d) abs_tile(d)
#elif defined(OP_EXP)
#define SFPU_INIT() exp_tile_init()
#define SFPU_OP(d) exp_tile(d)
#elif defined(OP_GELU)
#define SFPU_INIT() gelu_tile_init()
#define SFPU_OP(d) gelu_tile(d)
#elif defined(OP_GELU_ACC)
#define SFPU_INIT() gelu_tile_init<false>()
#define SFPU_OP(d) gelu_tile<false>(d)
#elif defined(OP_SILU)
#define SFPU_INIT() silu_tile_init()
#define SFPU_OP(d) silu_tile(d)
#elif defined(OP_SIGMOID)
#define SFPU_INIT() sigmoid_tile_init()
#define SFPU_OP(d) sigmoid_tile(d)
#elif defined(TC_IN)
#define SFPU_INIT() typecast_tile_init<TC_IN, TC_OUT>()
#define SFPU_OP(d) typecast_tile<TC_IN, TC_OUT>(d)
#endif
void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t num_iterations = get_arg_val<uint32_t>(1);
    uint32_t nr = get_arg_val<uint32_t>(2);
    constexpr tt::CBIndex cb_a = tt::CBIndex::c_0, cb_b = tt::CBIndex::c_1, cb_out = tt::CBIndex::c_16;
#if defined(OP_MATMUL)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out); matmul_init(cb_a, cb_b);
#elif defined(OP_ADD)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); add_init(cb_a, cb_b);
#elif defined(OP_SUB)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); sub_init(cb_a, cb_b);
#elif defined(OP_MUL)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); mul_init(cb_a, cb_b);
#elif defined(OPF_BCAST)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); bcast_init<BC_OP, BC_DIM>(cb_a, cb_b);
#elif defined(OPF_REDUCE)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); reduce_init<RD_TYPE, RD_DIM>(cb_a, cb_b, cb_out);
#elif defined(OP_TRANSPOSE)
    compute_kernel_hw_startup(cb_a, cb_out); transpose_init(cb_a);
#else
    compute_kernel_hw_startup(cb_a, cb_out); copy_init(cb_a);
#if defined(SFPU_INIT)
    SFPU_INIT();
#endif
#endif
    cb_wait_front(cb_a, nr);
#if defined(OPF_BINARY)
    cb_wait_front(cb_b, nr);
#endif
    uint32_t ia = 0, ib = 7 % nr;
#if defined(OP_COPY1) || defined(OP_COPYPACK)
    for (uint32_t it = 0; it < num_iterations; it++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            for (uint32_t r = 0; r < kRep; r++) {
                tile_regs_acquire();
                copy_tile(cb_a, ia, 0);
                tile_regs_commit(); tile_regs_wait();
#if defined(OP_COPYPACK)
                cb_reserve_back(cb_out, 1); pack_tile(0, cb_out); cb_push_back(cb_out, 1);
#endif
                tile_regs_release();
#if defined(OP_COPYPACK)
                cb_wait_front(cb_out, 1); cb_pop_front(cb_out, 1);
#endif
                if (++ia == nr) { ia = 0; }
            }
        }
    }
    return;
#endif
    for (uint32_t it = 0; it < num_iterations; it++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            tile_regs_acquire();
            for (uint32_t r = 0; r < kRep; r++) {
                const uint32_t d = r & 3u;
#if defined(OP_ADD)
                add_tiles(cb_a, cb_b, ia, ib, d);
#elif defined(OP_SUB)
                sub_tiles(cb_a, cb_b, ia, ib, d);
#elif defined(OP_MUL)
                mul_tiles(cb_a, cb_b, ia, ib, d);
#elif defined(OP_MATMUL)
                matmul_tiles(cb_a, cb_b, ia, ib, d);
#elif defined(OPF_BCAST)
                BC_TILES(cb_a, cb_b, ia, ib, d);
#elif defined(OPF_REDUCE)
                reduce_tile<RD_TYPE, RD_DIM>(cb_a, cb_b, ia, ib, d);
#elif defined(OP_TRANSPOSE)
                transpose_tile(cb_a, ia, d);
#elif defined(OP_BASE)
                (void)d;
#else
                copy_tile(cb_a, ia, d);
#if defined(SFPU_OP)
#if defined(INIT_EACH)
                SFPU_INIT();                     // re-initialise the SFPU before every issue, as ttnn's eltwise_sfpu kernel does per tile
#endif
                SFPU_OP(d);
#endif
#endif
                if (++ia == nr) { ia = 0; }
                if (++ib == nr) { ib = 0; }
            }
            tile_regs_commit(); tile_regs_wait(); tile_regs_release();
        }
    }
}
