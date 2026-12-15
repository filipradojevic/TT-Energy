// SPDX-License-Identifier: Apache-2.0
// pairmul reader (new kernel, not in tt-metal). For each output tile we need one tile of A and one of B.
//   B == 0 : serial    -> read A, barrier, read B, barrier            (1 request in flight)
//   B >= 1 : batched   -> reserve b tiles of A and b of B, issue 2b reads, one barrier, push both (2b in flight)
// A batch never crosses the end of the CB (C tiles), so b may be shorter at the end of a pass.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t a_addr = get_arg_val<uint32_t>(0), b_addr = get_arg_val<uint32_t>(1), start = get_arg_val<uint32_t>(2);
    uint32_t n = get_arg_val<uint32_t>(3), B = get_arg_val<uint32_t>(4), C = get_arg_val<uint32_t>(5);
    constexpr uint32_t cba = tt::CBIndex::c_0, cbb = tt::CBIndex::c_1;
    const uint32_t tb = get_tile_size(cba);
    constexpr auto aa = TensorAccessorArgs<0>();
    const auto a = TensorAccessor(aa, a_addr, tb);
    constexpr auto ba = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    const auto b = TensorAccessor(ba, b_addr, tb);
    if (B == 0) {
        for (uint32_t t = 0; t < n; t++) {
            cb_reserve_back(cba, 1); noc_async_read_tile(start + t, a, get_write_ptr(cba)); noc_async_read_barrier(); cb_push_back(cba, 1);
            cb_reserve_back(cbb, 1); noc_async_read_tile(start + t, b, get_write_ptr(cbb)); noc_async_read_barrier(); cb_push_back(cbb, 1);
        }
        return;
    }
    uint32_t pos = 0;
    for (uint32_t t = 0; t < n;) {
        uint32_t k = (n - t) < B ? (n - t) : B; if (k > C - pos) { k = C - pos; }
        cb_reserve_back(cba, k); cb_reserve_back(cbb, k);
        uint32_t la = get_write_ptr(cba), lb = get_write_ptr(cbb);
        for (uint32_t j = 0; j < k; j++) { noc_async_read_tile(start + t + j, a, la + j * tb); noc_async_read_tile(start + t + j, b, lb + j * tb); }
        noc_async_read_barrier();
        cb_push_back(cba, k); cb_push_back(cbb, k);
        pos += k; if (pos == C) { pos = 0; }
        t += k;
    }
}
