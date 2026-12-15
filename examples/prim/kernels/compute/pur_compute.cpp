// SPDX-License-Identifier: Apache-2.0
// pur: PURE stages (21. 10. 2026), an extension of the kernel ladder lad_compute.cpp below the compute API (LLK level).
// Each stage alone: unpack L1 -> srcA/srcB, operation srcA,srcB -> dest, pack dest -> L1. New variants (one instruction apart):
//   PUR_UA  : unpack A only (llk_unpack_A, as copy_tile), the math thread only releases srcA/srcB (STALLWAIT + SETRWC CLR_AB)
//   PUR_UAB : unpack A and B (llk_unpack_AB, as add_tiles), math only releases
//   PUR_UMM : K_REP x unpack for matmul (llk_unpack_AB_matmul), math only releases
//   OP_ADD_NP / OP_SUB_NP / OP_MUL_NP : add / sub / mul without pack
//   eps_unpack(A) = UA - S0, eps_unpack(A,B) = UAB - S0, eps_datacopy = C - UA, eps_op,FPU(pure) = ADD_NP - UAB,
//   eps_MAC(pure) = [MP(32) - MP(8) - UMM(32) + UMM(8)] / (24 x 32768); eps_pack = CP - C and eps_op,SFPU = CPx - CP as before.
// Original ladder description:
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
#if defined(OP_ADD_NP)
#define OP_ADD 1
#define PUR_NOPACK 1
#elif defined(OP_SUB_NP)
#define OP_SUB 1
#define PUR_NOPACK 1
#elif defined(OP_MUL_NP)
#define OP_MUL 1
#define PUR_NOPACK 1
#endif
#if defined(PUR_UA) || defined(PUR_UAB) || defined(PUR_UMM)
#define PUR_NOPACK 1
#endif
#if defined(PUR_UAB) || defined(PUR_UMM)
#define OPF_BINARY 1
#endif
#ifdef TRISC_MATH
// release srcA and srcB without any computation: wait until the unpacker has marked the source(s) valid, then clear both.
// llk_unpack_A marks only srcA valid (copy_tile's MOVA2D waits only for srcA), llk_unpack_AB / _AB_matmul mark both.
inline void pur_clear_a() {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD);
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
}
inline void pur_clear_ab() {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
}
#endif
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
#if defined(OP_MATMUL) || defined(PUR_UMM)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out); matmul_init(cb_a, cb_b);
#elif defined(PUR_UAB)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); add_init(cb_a, cb_b);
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
    for (uint32_t it = 0; it < num_iterations; it++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
#if defined(LAD_S0)
            // nothing: hand-off and CB only
#elif defined(PUR_UA)
            UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(cb_a, ia)));
            MATH((pur_clear_a()));
#elif defined(PUR_UAB)
            UNPACK((llk_unpack_AB(cb_a, cb_b, ia, ib)));
            MATH((pur_clear_ab()));
#elif defined(PUR_UMM)
            for (uint32_t r = 0; r < kRep; r++) {
                UNPACK((llk_unpack_AB_matmul(cb_a, cb_b, ia, ib)));
                MATH((pur_clear_ab()));
                if (++ia == nr) { ia = 0; }
                if (++ib == nr) { ib = 0; }
            }
#elif defined(OP_ADD)
            add_tiles(cb_a, cb_b, ia, ib, 0);
#elif defined(OP_SUB)
            sub_tiles(cb_a, cb_b, ia, ib, 0);
#elif defined(OP_MUL)
            mul_tiles(cb_a, cb_b, ia, ib, 0);
#elif defined(OPF_BCAST)
            BC_TILES(cb_a, cb_b, ia, ib, 0);
#elif defined(OPF_REDUCE)
            reduce_tile<RD_TYPE, RD_DIM>(cb_a, cb_b, ia, ib, 0);
#elif defined(OP_TRANSPOSE)
            transpose_tile(cb_a, ia, 0);
#elif defined(OP_MATMUL)
            for (uint32_t r = 0; r < kRep; r++) {          // K_REP inner tiles accumulate into one output tile
                matmul_tiles(cb_a, cb_b, ia, ib, 0);
                if (++ia == nr) { ia = 0; }
                if (++ib == nr) { ib = 0; }
            }
#else
            copy_tile(cb_a, ia, 0);                           // LAD_C, LAD_CP and every SFPU op
#if defined(SFPU_OP)
#if defined(INIT_EACH)
            SFPU_INIT();
#endif
            SFPU_OP(0);
#endif
#endif
            tile_regs_commit();
            tile_regs_wait();
#if !defined(LAD_S0) && !defined(LAD_C) && !defined(PUR_NOPACK)
            pack_tile(0, cb_out);
#endif
            tile_regs_release();
            cb_push_back(cb_out, 1);
#if !defined(OP_MATMUL) && !defined(PUR_UMM)
            if (++ia == nr) { ia = 0; }
            if (++ib == nr) { ib = 0; }
#endif
        }
    }
}
