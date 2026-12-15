// SPDX-License-Identifier: Apache-2.0
// opcal: cost of ONE operation inside a Tensix core. Operands A, B are resident in L1 (read once), no NoC traffic.
// Per "step" (one per tile of the core's share): acquire dst, issue K_REP operations, release dst. No pack unless OPCAL_PACK.
//   OP_BASE : no operation (loop + dst acquire/release only)            -> osnovica
//   OP_UNPACK: copy_tile(A) K times (unpack + datacopy)
//   OP_ADD / OP_SUB / OP_MUL : K binary FPU ops on (A,B)                 (each call unpacks A and B)
//   OP_MATMUL: K matmul_tiles(A,B)                                        (each = 32x32x32 MAC = 65536 FLOP)
//   OP_EXP / OP_GELU : copy_tile(A) once per step, then K SFPU ops on dst
// DST_IND : operation r goes to dst index r % 4 (independent);  default: dst 0 (same register)
// OPCAL_PACK: pack dst 0 to cb_16 once per step (writer sinks it)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/compute_kernel_api.h"
#ifndef K_REP
#define K_REP 1
#endif
constexpr uint32_t kRep = K_REP;
#if defined(DST_IND)
#define DSTI(r) ((r) & 3u)
#else
#define DSTI(r) 0u
#endif
void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t num_iterations = get_arg_val<uint32_t>(1);
    constexpr tt::CBIndex cb_a = tt::CBIndex::c_0, cb_b = tt::CBIndex::c_1, cb_out = tt::CBIndex::c_16;
#if defined(OP_MATMUL)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out); matmul_init(cb_a, cb_b);
#elif defined(OP_ADD)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); add_init(cb_a, cb_b);
#elif defined(OP_SUB)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); sub_init(cb_a, cb_b);
#elif defined(OP_MUL)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out); mul_init(cb_a, cb_b);
#else
    compute_kernel_hw_startup(cb_a, cb_out); copy_init(cb_a);
#if defined(OP_EXP)
    exp_tile_init();
#elif defined(OP_GELU)
    gelu_tile_init();
#elif defined(OP_ABS)
    abs_tile_init();
#endif
#endif
    cb_wait_front(cb_a, 1); cb_wait_front(cb_b, 1);
    for (uint32_t it = 0; it < num_iterations; it++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            tile_regs_acquire();
#if defined(OP_ADD)
            for (uint32_t r = 0; r < kRep; r++) { add_tiles(cb_a, cb_b, 0, 0, DSTI(r)); }
#elif defined(OP_SUB)
            for (uint32_t r = 0; r < kRep; r++) { sub_tiles(cb_a, cb_b, 0, 0, DSTI(r)); }
#elif defined(OP_MUL)
            for (uint32_t r = 0; r < kRep; r++) { mul_tiles(cb_a, cb_b, 0, 0, DSTI(r)); }
#elif defined(OP_MATMUL)
            for (uint32_t r = 0; r < kRep; r++) { matmul_tiles(cb_a, cb_b, 0, 0, DSTI(r)); }
#elif defined(OP_UNPACK)
            for (uint32_t r = 0; r < kRep; r++) { copy_tile(cb_a, 0, DSTI(r)); }
#elif defined(OP_EXP)
            copy_tile(cb_a, 0, 0);
#if defined(DST_IND)
            copy_tile(cb_a, 0, 1); copy_tile(cb_a, 0, 2); copy_tile(cb_a, 0, 3);
#endif
            for (uint32_t r = 0; r < kRep; r++) { exp_tile(DSTI(r)); }
#elif defined(OP_GELU)
            copy_tile(cb_a, 0, 0);
#if defined(DST_IND)
            copy_tile(cb_a, 0, 1); copy_tile(cb_a, 0, 2); copy_tile(cb_a, 0, 3);
#endif
            for (uint32_t r = 0; r < kRep; r++) { gelu_tile(DSTI(r)); }
#elif defined(OP_ABS)
            copy_tile(cb_a, 0, 0);
            for (uint32_t r = 0; r < kRep; r++) { abs_tile(DSTI(r)); }
#endif
            tile_regs_commit(); tile_regs_wait();
#if defined(OPCAL_PACK)
            cb_reserve_back(cb_out, 1); pack_tile(0, cb_out); cb_push_back(cb_out, 1);
#endif
            tile_regs_release();
        }
    }
}
