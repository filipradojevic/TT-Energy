// SPDX-License-Identifier: Apache-2.0
// nocx, path P3 (core-to-core): the sender writes tiles from its L1 straight into the L1 of one receiver core,
// B writes in flight before one barrier, and after every BLK tiles it increments a semaphore on the receiver (code S1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t rx = get_arg_val<uint32_t>(0), ry = get_arg_val<uint32_t>(1);
    const uint32_t T = get_arg_val<uint32_t>(2), B = get_arg_val<uint32_t>(3), BLK = get_arg_val<uint32_t>(4);
    const uint32_t iters = get_arg_val<uint32_t>(5), C = get_arg_val<uint32_t>(6), tb = get_arg_val<uint32_t>(7);
    const uint32_t src_dram = get_arg_val<uint32_t>(8);
    const uint32_t sem = get_semaphore(get_arg_val<uint32_t>(9));
    constexpr uint32_t cb_src = tt::CBIndex::c_0, cb_dst = tt::CBIndex::c_1;
    const uint32_t src = get_write_ptr(cb_src), dst = get_write_ptr(cb_dst);   // same L1 addresses on every core of the program
    {   // random data: C tiles from DRAM into the source buffer, once
        constexpr auto args = TensorAccessorArgs<0>();
        const auto s = TensorAccessor(args, src_dram, tb);
        for (uint32_t j = 0; j < C; j++) { noc_async_read_tile(j, s, src + j * tb); }
        noc_async_read_barrier();
    }
    const uint64_t rsem = get_noc_addr(rx, ry, sem);
    uint32_t in_blk = 0, slot = 0;
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < T;) {
            const uint32_t b = (T - t) < B ? (T - t) : B;
            for (uint32_t j = 0; j < b; j++) {
                noc_async_write(src + slot * tb, get_noc_addr(rx, ry, dst + slot * tb), tb);
                if (++slot == C) { slot = 0; }
            }
            noc_async_write_barrier();
            t += b; in_blk += b;
            if (in_blk >= BLK) { noc_semaphore_inc(rsem, in_blk / BLK); in_blk %= BLK; }
        }
    }
    if (in_blk > 0) { noc_semaphore_inc(rsem, 1); }
    noc_async_atomic_barrier();
}
