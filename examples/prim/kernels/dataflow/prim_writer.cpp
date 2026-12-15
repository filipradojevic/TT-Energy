// SPDX-License-Identifier: Apache-2.0
// prim writer. Modes: W_STREAM (cb_16 tiles -> DRAM), W_SINK (consume cb_16 without any NoC traffic),
// W_MCAST (core 0 multicasts its cb_16 tile to every core of the grid, others sink).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t dst_addr = get_arg_val<uint32_t>(0);
    uint32_t tile_start = get_arg_val<uint32_t>(1);
    uint32_t num_tiles = get_arg_val<uint32_t>(2);
    uint32_t num_iterations = get_arg_val<uint32_t>(3);
    uint32_t is_sender = get_arg_val<uint32_t>(4);
    uint32_t mc_sx = get_arg_val<uint32_t>(5), mc_sy = get_arg_val<uint32_t>(6), mc_ex = get_arg_val<uint32_t>(7), mc_ey = get_arg_val<uint32_t>(8);
    uint32_t num_dests = get_arg_val<uint32_t>(9);
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr auto d_args = TensorAccessorArgs<0>();
    const auto d = TensorAccessor(d_args, dst_addr, tile_bytes);
    for (uint32_t iter = 0; iter < num_iterations; iter++) {
        for (uint32_t t = 0; t < num_tiles; t++) {
            cb_wait_front(cb_out, 1);
#if defined(W_STREAM)
            noc_async_write_tile(tile_start + t, d, get_read_ptr(cb_out));
            noc_async_write_barrier();
#elif defined(W_MCAST)
            if (is_sender) {
                const uint32_t src = get_read_ptr(cb_out);
                const uint64_t mc = get_noc_multicast_addr(mc_sx, mc_sy, mc_ex, mc_ey, src);
                noc_async_write_multicast(src, mc, tile_bytes, num_dests);
                noc_async_write_barrier();
            }
#endif
            cb_pop_front(cb_out, 1);
        }
    }
}
