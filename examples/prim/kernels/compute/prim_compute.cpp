// SPDX-License-Identifier: Apache-2.0
// prim compute. One primitive per mode (host define). "step" = one tile of work; K = repetitions inside the step.
//  C_PASS      : handshake only (pop in, push out), no unpack/math/pack           -> read/write/rw/l1copy/mcast modes
//  C_POPIN     : pop input only (no output)                                        -> read mode
//  C_PUSHOUT   : push output only (no input)                                       -> write / mcast modes
//  C_UNPACK_A  : copy_tile (unpack A + datacopy) per step, no pack                 (operand resident)
//  C_MUL1      : one mul_tiles(A,B) per step (unpack A,B + one FPU multiply)       (operands resident)
//  C_MUL_K     : K mul_tiles(A,B) per step                                          -> math-only cost = (MUL_K - MUL1)/(K-1)
//  C_ADD_K     : K add_tiles(A,B) per step
//  C_MATMUL_K  : K matmul_tiles(A,B) per step
//  C_SFPU_EXP_K / C_SFPU_GELU_K : copy_tile + K exp/gelu on the register tile
//  C_PACK      : pack_tile per step (register garbage -> cb_16), writer sinks       (no unpack)
//  C_UNPACK_PACK : copy_tile + pack_tile per step (resident operand, writer sinks)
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
void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t num_iterations = get_arg_val<uint32_t>(1);
    constexpr tt::CBIndex cb_a = tt::CBIndex::c_0, cb_b = tt::CBIndex::c_1, cb_out = tt::CBIndex::c_16;
#if defined(C_PASS)
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { cb_wait_front(cb_a, 1); cb_pop_front(cb_a, 1); cb_reserve_back(cb_out, 1); cb_push_back(cb_out, 1); }
#elif defined(C_POPIN)
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { cb_wait_front(cb_a, 1); cb_pop_front(cb_a, 1); }
#elif defined(C_PUSHOUT)
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { cb_reserve_back(cb_out, 1); cb_push_back(cb_out, 1); }
#elif defined(C_UNPACK_A)
    compute_kernel_hw_startup(cb_a, cb_out); copy_init(cb_a); cb_wait_front(cb_a, 1);
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { tile_regs_acquire(); copy_tile(cb_a, 0, 0); tile_regs_commit(); tile_regs_wait(); tile_regs_release(); }
#elif defined(C_MUL1) || defined(C_MUL_K) || defined(C_ADD_K)
    compute_kernel_hw_startup(cb_a, cb_b, cb_out);
#if defined(C_ADD_K)
    add_init(cb_a, cb_b);
#else
    mul_init(cb_a, cb_b);
#endif
    cb_wait_front(cb_a, 1); cb_wait_front(cb_b, 1);
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) {
        tile_regs_acquire();
#if defined(C_MUL1)
        mul_tiles(cb_a, cb_b, 0, 0, 0);
#elif defined(C_ADD_K)
        for (uint32_t r = 0; r < kRep; r++) { add_tiles(cb_a, cb_b, 0, 0, 0); }
#else
        for (uint32_t r = 0; r < kRep; r++) { mul_tiles(cb_a, cb_b, 0, 0, 0); }
#endif
        tile_regs_commit(); tile_regs_wait(); tile_regs_release();
    }
#elif defined(C_MATMUL_K)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out); matmul_init(cb_a, cb_b); cb_wait_front(cb_a, 1); cb_wait_front(cb_b, 1);
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { tile_regs_acquire(); for (uint32_t r = 0; r < kRep; r++) { matmul_tiles(cb_a, cb_b, 0, 0, 0); } tile_regs_commit(); tile_regs_wait(); tile_regs_release(); }
#elif defined(C_SFPU_EXP_K) || defined(C_SFPU_GELU_K)
    compute_kernel_hw_startup(cb_a, cb_out); copy_init(cb_a);
#if defined(C_SFPU_EXP_K)
    exp_tile_init();
#else
    gelu_tile_init();
#endif
    cb_wait_front(cb_a, 1);
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) {
        tile_regs_acquire(); copy_tile(cb_a, 0, 0);
#if defined(C_SFPU_EXP_K)
        for (uint32_t r = 0; r < kRep; r++) { exp_tile(0); }
#else
        for (uint32_t r = 0; r < kRep; r++) { gelu_tile(0); }
#endif
        tile_regs_commit(); tile_regs_wait(); tile_regs_release();
    }
#elif defined(C_PACK)
    compute_kernel_hw_startup(cb_a, cb_out); copy_init(cb_a);
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { tile_regs_acquire(); tile_regs_commit(); tile_regs_wait(); cb_reserve_back(cb_out, 1); pack_tile(0, cb_out); cb_push_back(cb_out, 1); tile_regs_release(); }
#elif defined(C_UNPACK_PACK)
    compute_kernel_hw_startup(cb_a, cb_out); copy_init(cb_a); cb_wait_front(cb_a, 1);
    for (uint32_t it = 0; it < num_iterations; it++) for (uint32_t t = 0; t < num_tiles; t++) { tile_regs_acquire(); copy_tile(cb_a, 0, 0); tile_regs_commit(); tile_regs_wait(); cb_reserve_back(cb_out, 1); pack_tile(0, cb_out); cb_push_back(cb_out, 1); tile_regs_release(); }
#else
#error "prim_compute: no mode define"
#endif
}
