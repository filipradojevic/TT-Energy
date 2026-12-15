// SPDX-License-Identifier: Apache-2.0
// lad: kernel ladder (validation of Table 5, 21. 10. 2026). The step per tile has EXACTLY the structure of a real ttnn
// streaming compute kernel (eltwise_identity / eltwise_sfpu / binary_ng):
//     cb_reserve_back(out) ; tile_regs_acquire ; [UNPACK + OP into dest 0] ; tile_regs_commit ; tile_regs_wait ;
//     [pack_tile(0, out)] ; tile_regs_release ; cb_push_back(out)          (the writer W_SINK pops every tile)
// Operands: NR random tiles of A and B resident in L1 (reader R_RES_AB), every step takes the NEXT tile (fresh data, no NoC).
// The variants differ in exactly one instruction, so every constant is the difference of two neighbours:
//   LAD_S0 : nothing inside                         -> eps_step  = dyn(S0) per tile (hand-off + CB, no data)
//   LAD_C  : copy_tile(A[i])                         -> eps_unpack = C  - S0
//   LAD_CP : copy_tile(A[i]) + pack                  -> eps_pack   = CP - C
//   SFPU op x: copy_tile(A[i]) + x(dest) + pack       -> eps_op,x   = CPx - CP
//   FPU op y : y_tiles(A[i], B[j]) + pack              -> eps_op,y   = AP - S0 - eps_pack   (unpack of both operands included)
//   OP_MATMUL: K_REP x matmul_tiles(A[i], B[j]) accumulated in dest + pack (one output tile per step)
//                                                    -> eps_MAC = [MP(K) - MP(K')] / ((K - K') 32768)
// i runs over 0..NR-1, j = i + 7 (mod NR); one tile of the core's share per step.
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
// ---- sync variants (2 Dec 2026): selected by STREAM_K = code (define K_REP, unused by non-matmul ops; matmul must keep K_REP < 100):
//   100 v_base, 101 v_nr, 102 v_vec, 103 v_iw, 104 v_iwp, 105 v_pp, 106 v_ie, 107 v_fie, 111/112/114/118 v_t1/t2/t4/t8
// Each variant changes ONE synchronization element of the step relative to v_base (= the structure above):
//   v_base : as above                                           v_nr  : output reserve only every 32 tiles (push every tile):
//            no per-tile back-pressure; the check every 32 tiles only keeps the writer's page counter from wrapping
//   v_vec  : v_nr + inputs popped every tile, no wait, index 0 (= vecadd_sharding: no reader, no writer back-pressure)
//   v_iw   : + cb_wait_front(in, 1) every tile (input already there: unpack-side poll only)
//   v_iwp  : + wait(in,1) / pop(in,1) on unpack AND push(in,1) on pack every tile (self-fed input CB, never empty)
//   v_pp   : + push(in,1) on pack every tile only (subtract from v_iwp -> unpack-side wait+pop)
//   v_ie   : + init every tile: SFPU op -> <op>_tile_init only (as unary_ng); FPU binary -> <op>_tiles_init; copy -> copy init
//   v_fie  : v_iwp + v_ie (structure of the unary_ng kernel: input wait/pop, SFPU init and output reserve/push every tile)
//   v_t<T> : v_nr with T tiles per tile_regs acquire (T = 1, 2, 4, 8), packed out-of-order to output slot 0
#if K_REP == 101   // v_nr
#define V_NORES 1
#elif K_REP == 102   // v_vec
#define V_NORES 1
#define V_POPIN 1
#elif K_REP == 103   // v_iw
#define V_INWAIT 1
#elif K_REP == 104   // v_iwp
#define V_FEED 1
#elif K_REP == 105   // v_pp
#define V_PUSHIN 1
#elif K_REP == 106   // v_ie
#define V_IE 1
#elif K_REP == 107   // v_fie
#define V_FEED 1
#define V_IE 1
#elif K_REP == 111   // v_t1
#define V_NORES 1
#define V_T 1
#elif K_REP == 112   // v_t2
#define V_NORES 1
#define V_T 2
#elif K_REP == 114   // v_t4
#define V_NORES 1
#define V_T 4
#elif K_REP == 118   // v_t8
#define V_NORES 1
#define V_T 8
#endif
#if defined(V_T)
#define V_OOO 1
#else
#define V_T 1
#endif
#if defined(V_POPIN) || defined(V_FEED)
#define V_IDX0 1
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
#if defined(V_IDX0)
    ib = 0;
#endif
    for (uint32_t it = 0; it < num_iterations; it++) {
        for (uint32_t t = 0; t < num_tiles; t += V_T) {
#if !defined(V_NORES)
            cb_reserve_back(cb_out, 1);
#else
            if ((t & 31u) == 0) { cb_reserve_back(cb_out, 1); }   // bound the lead over the popping writer (16-bit page counters)
#endif
#if defined(V_INWAIT) || defined(V_FEED)
            cb_wait_front(cb_a, 1);
#if defined(OPF_BINARY)
            cb_wait_front(cb_b, 1);
#endif
#endif
            tile_regs_acquire();
            for (uint32_t d = 0; d < V_T; d++) {
#if defined(V_IDX0)
            const uint32_t xa = 0, xb = 0;
#else
            const uint32_t xa = ia, xb = ib;
#endif
#if defined(V_IE)
#if defined(OP_ADD)
            add_tiles_init(cb_a, cb_b);
#elif defined(OP_SUB)
            sub_tiles_init(cb_a, cb_b);
#elif defined(OP_MUL)
            mul_tiles_init(cb_a, cb_b);
#elif defined(SFPU_INIT)
            SFPU_INIT();                                      // as SFPU_OP_CHAIN_0 in unary_ng eltwise_sfpu.cpp
#elif !defined(LAD_S0) && !defined(OPF_BINARY) && !defined(OP_TRANSPOSE)
            copy_tile_to_dst_init_short(cb_a);
#endif
#endif
#if defined(LAD_S0)
            // nothing: hand-off and CB only
#elif defined(OP_ADD)
            add_tiles(cb_a, cb_b, xa, xb, d);
#elif defined(OP_SUB)
            sub_tiles(cb_a, cb_b, xa, xb, d);
#elif defined(OP_MUL)
            mul_tiles(cb_a, cb_b, xa, xb, d);
#elif defined(OPF_BCAST)
            BC_TILES(cb_a, cb_b, xa, xb, d);
#elif defined(OPF_REDUCE)
            reduce_tile<RD_TYPE, RD_DIM>(cb_a, cb_b, xa, xb, d);
#elif defined(OP_TRANSPOSE)
            transpose_tile(cb_a, xa, d);
#elif defined(OP_MATMUL)
            for (uint32_t r = 0; r < kRep; r++) {          // K_REP inner tiles accumulate into one output tile
                matmul_tiles(cb_a, cb_b, ia, ib, d);
                if (++ia == nr) { ia = 0; }
                if (++ib == nr) { ib = 0; }
            }
#else
            copy_tile(cb_a, xa, d);                           // LAD_C, LAD_CP and every SFPU op
#if defined(SFPU_OP)
#if defined(INIT_EACH)
            SFPU_INIT();
#endif
            SFPU_OP(d);
#endif
#endif
#if !defined(OP_MATMUL)
            if (++ia == nr) { ia = 0; }
            if (++ib == nr) { ib = 0; }
#endif
            }
            tile_regs_commit();
#if defined(V_POPIN) || defined(V_FEED)
            cb_pop_front(cb_a, 1);
#if defined(OPF_BINARY)
            cb_pop_front(cb_b, 1);
#endif
#endif
            tile_regs_wait();
#if !defined(LAD_S0) && !defined(LAD_C)
            for (uint32_t d = 0; d < V_T; d++) {
#if defined(V_OOO)
                pack_tile<true>(d, cb_out, 0);
#else
                pack_tile(d, cb_out);
#endif
            }
#endif
            tile_regs_release();
            for (uint32_t d = 0; d < V_T; d++) { cb_push_back(cb_out, 1); }
#if defined(V_FEED) || defined(V_PUSHIN)
            cb_push_back(cb_a, 1);
#if defined(OPF_BINARY)
            cb_push_back(cb_b, 1);
#endif
#endif
        }
    }
}
