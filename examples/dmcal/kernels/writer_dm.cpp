// SPDX-License-Identifier: Apache-2.0
// dmcal writer: writes tiles to one DRAM-interleaved tensor in batches of W requests in flight, then one barrier.
// use_cb = 0: source is the CB memory as is (pure write path); use_cb = 1: waits for the reader's batch.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t dst = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    uint32_t W = get_arg_val<uint32_t>(3), iters = get_arg_val<uint32_t>(4), use_cb = get_arg_val<uint32_t>(5), C = get_arg_val<uint32_t>(6);  // C = CB size in tiles
    uint32_t pre_src = get_arg_val<uint32_t>(7);   // != 0: preload C tiles of random data from this DRAM buffer (write-only mode)
    constexpr uint32_t cb = tt::CBIndex::c_0;
    const uint32_t tb = get_arg_val<uint32_t>(8);   // page size in bytes (DM_PAGE tiles)
    constexpr auto args = TensorAccessorArgs<0>();
    const auto d = TensorAccessor(args, dst, tb);
    if (pre_src != 0 && use_cb == 0) {
        constexpr auto sargs = TensorAccessorArgs<args.next_compile_time_args_offset()>();
        const auto s = TensorAccessor(sargs, pre_src, tb);
        uint32_t l1 = get_read_ptr(cb);
        for (uint32_t j = 0; j < C; j++) { noc_async_read_tile(j, s, l1 + j * tb); }   // pages 0..C-1 always exist
        noc_async_read_barrier();
    }
    uint32_t pos = 0;  // position in the CB (tiles); a batch never crosses the CB end
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < n;) {
            uint32_t w = (n - t) < W ? (n - t) : W; if (w > C - pos) { w = C - pos; }
            if (use_cb) { cb_wait_front(cb, w); }
            uint32_t l1 = get_read_ptr(cb);
            for (uint32_t j = 0; j < w; j++) { noc_async_write_tile(start + t + j, d, l1 + j * tb); }
            noc_async_write_barrier();
            if (use_cb) { cb_pop_front(cb, w); }
            pos += w; if (pos == C) { pos = 0; }
            t += w;
        }
    }
}
