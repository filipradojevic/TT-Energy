// SPDX-License-Identifier: Apache-2.0
// nocx, path P4 (multicast): per block of BLK tiles the sender waits until all k receivers report "buffer free",
// multicasts the block from its L1 to the L1 of the k receivers with one request (code R3), then multicasts the
// "tiles arrived" flag (two-way handshake, code S2). Blocks alternate between two halves of the source buffer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t xs = get_arg_val<uint32_t>(0), ys = get_arg_val<uint32_t>(1), xe = get_arg_val<uint32_t>(2), ye = get_arg_val<uint32_t>(3);
    const uint32_t k = get_arg_val<uint32_t>(4), BLK = get_arg_val<uint32_t>(5), T = get_arg_val<uint32_t>(6), iters = get_arg_val<uint32_t>(7);
    const uint32_t tb = get_arg_val<uint32_t>(8), src_dram = get_arg_val<uint32_t>(9);
    const uint32_t ready = get_semaphore(get_arg_val<uint32_t>(10)), valid = get_semaphore(get_arg_val<uint32_t>(11));
    constexpr uint32_t cb_src = tt::CBIndex::c_0, cb_dst = tt::CBIndex::c_1;
    const uint32_t src = get_write_ptr(cb_src), dst = get_write_ptr(cb_dst);
    {   // random data: 2*BLK tiles from DRAM into the source buffer, once
        constexpr auto args = TensorAccessorArgs<0>();
        const auto s = TensorAccessor(args, src_dram, tb);
        for (uint32_t j = 0; j < 2 * BLK; j++) { noc_async_read_tile(j, s, src + j * tb); }
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
    volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid);
    const uint64_t mc_valid = get_noc_multicast_addr(xs, ys, xe, ye, valid);
    uint32_t half = 0;
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < T; t += BLK) {
            noc_semaphore_wait(ready_ptr, k);
            noc_semaphore_set(ready_ptr, 0);
            const uint32_t off = half * BLK * tb; half ^= 1;
            noc_async_write_multicast(src + off, get_noc_multicast_addr(xs, ys, xe, ye, dst + off), BLK * tb, k);
            *valid_ptr = 1;
            noc_semaphore_set_multicast(valid, mc_valid, k);
            noc_async_write_barrier();
        }
    }
}
