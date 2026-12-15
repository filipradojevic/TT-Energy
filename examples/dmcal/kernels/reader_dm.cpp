// SPDX-License-Identifier: Apache-2.0
// dmcal reader: reads tiles from one DRAM-interleaved tensor in batches of R requests in flight, then one barrier.
// use_cb = 0: data lands in the CB memory and is overwritten (pure read path); use_cb = 1: batch is pushed to the writer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t src = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    uint32_t R = get_arg_val<uint32_t>(3), iters = get_arg_val<uint32_t>(4), use_cb = get_arg_val<uint32_t>(5), C = get_arg_val<uint32_t>(6);  // C = CB size in tiles
    constexpr uint32_t cb = tt::CBIndex::c_0;
    const uint32_t tb = get_arg_val<uint32_t>(7);   // page size in bytes (DM_PAGE tiles)
    constexpr auto args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(args, src, tb);
    uint32_t pos = 0;  // position in the CB (tiles); a batch never crosses the CB end
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < n;) {
            uint32_t r = (n - t) < R ? (n - t) : R; if (r > C - pos) { r = C - pos; }
            if (use_cb) { cb_reserve_back(cb, r); }
            uint32_t l1 = get_write_ptr(cb);
            for (uint32_t j = 0; j < r; j++) { noc_async_read_tile(start + t + j, s, l1 + j * tb); }
            noc_async_read_barrier();
            if (use_cb) { cb_push_back(cb, r); }
            pos += r; if (pos == C) { pos = 0; }
            t += r;
        }
    }
}
