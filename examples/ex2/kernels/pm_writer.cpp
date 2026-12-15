// SPDX-License-Identifier: Apache-2.0
// pairmul writer: W tiles per barrier (W >= 1); a batch never crosses the end of the CB (C tiles).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t d_addr = get_arg_val<uint32_t>(0), start = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    uint32_t W = get_arg_val<uint32_t>(3), C = get_arg_val<uint32_t>(4);
    constexpr uint32_t cbo = tt::CBIndex::c_16;
    const uint32_t tb = get_tile_size(cbo);
    constexpr auto da = TensorAccessorArgs<0>();
    const auto d = TensorAccessor(da, d_addr, tb);
    uint32_t pos = 0;
    for (uint32_t t = 0; t < n;) {
        uint32_t k = (n - t) < W ? (n - t) : W; if (k > C - pos) { k = C - pos; }
        cb_wait_front(cbo, k);
        uint32_t l1 = get_read_ptr(cbo);
        for (uint32_t j = 0; j < k; j++) { noc_async_write_tile(start + t + j, d, l1 + j * tb); }
        noc_async_write_barrier();
        cb_pop_front(cbo, k);
        pos += k; if (pos == C) { pos = 0; }
        t += k;
    }
}
