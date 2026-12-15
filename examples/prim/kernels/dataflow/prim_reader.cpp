// SPDX-License-Identifier: Apache-2.0
// prim reader. Modes (host define): R_STREAM_A (tile stream of A into cb_0), R_STREAM_AB (A into cb_0 and B into cb_1),
// R_ONCE_A / R_ONCE_AB (deliver one tile per CB and stop: operands stay resident in L1), R_RES_AB (NR tiles per CB, resident),
// R_L1COPY (one DRAM tile into cb_0 once, then stream copies of a tile from the NEIGHBOUR core's L1 into cb_0: NoC L1->L1).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0);
    uint32_t b_addr = get_arg_val<uint32_t>(1);
    uint32_t tile_start = get_arg_val<uint32_t>(2);
    uint32_t num_tiles = get_arg_val<uint32_t>(3);
    uint32_t num_iterations = get_arg_val<uint32_t>(4);
    uint32_t nbr_x = get_arg_val<uint32_t>(5);
    uint32_t nbr_y = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_a = tt::CBIndex::c_0, cb_b = tt::CBIndex::c_1;
    const uint32_t tile_bytes = get_tile_size(cb_a);
    constexpr auto a_args = TensorAccessorArgs<0>();
    const auto a = TensorAccessor(a_args, a_addr, tile_bytes);
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto b = TensorAccessor(b_args, b_addr, tile_bytes);
#if defined(R_ONCE_A) || defined(R_ONCE_AB)
    cb_reserve_back(cb_a, 1); noc_async_read_tile(tile_start, a, get_write_ptr(cb_a)); noc_async_read_barrier(); cb_push_back(cb_a, 1);
#if defined(R_ONCE_AB)
    cb_reserve_back(cb_b, 1); noc_async_read_tile(tile_start, b, get_write_ptr(cb_b)); noc_async_read_barrier(); cb_push_back(cb_b, 1);
#endif
#elif defined(R_RES_AB)
    // opf: NR distinct tiles of A and of B (this core's own tiles, wrapping at the end of the tensor) stay resident in L1
    const uint32_t nr = get_arg_val<uint32_t>(7), total = get_arg_val<uint32_t>(8);
    cb_reserve_back(cb_a, nr); cb_reserve_back(cb_b, nr);
    for (uint32_t i = 0; i < nr; i++) {
        const uint32_t id = (tile_start + i) % total;
        noc_async_read_tile(id, a, get_write_ptr(cb_a) + i * tile_bytes);
        noc_async_read_tile(id, b, get_write_ptr(cb_b) + i * tile_bytes);
    }
    noc_async_read_barrier(); cb_push_back(cb_a, nr); cb_push_back(cb_b, nr);
#elif defined(R_L1COPY)
    // seed: one real tile in this core's cb_0 slot 0 (same L1 address on every core of the identical program)
    cb_reserve_back(cb_a, 1); const uint32_t seed_addr = get_write_ptr(cb_a);
    noc_async_read_tile(tile_start, a, seed_addr); noc_async_read_barrier(); cb_push_back(cb_a, 1);
    const uint64_t nbr_src = get_noc_addr(nbr_x, nbr_y, seed_addr);
    for (uint32_t iter = 0; iter < num_iterations; iter++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            cb_reserve_back(cb_a, 1);
            noc_async_read(nbr_src, get_write_ptr(cb_a), tile_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_a, 1);
        }
    }
#else
    for (uint32_t iter = 0; iter < num_iterations; iter++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            cb_reserve_back(cb_a, 1); noc_async_read_tile(tile_start + t, a, get_write_ptr(cb_a)); noc_async_read_barrier(); cb_push_back(cb_a, 1);
#if defined(R_STREAM_AB)
            cb_reserve_back(cb_b, 1); noc_async_read_tile(tile_start + t, b, get_write_ptr(cb_b)); noc_async_read_barrier(); cb_push_back(cb_b, 1);
#endif
        }
    }
#endif
}
