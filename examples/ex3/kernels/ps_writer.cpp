// SPDX-License-Identifier: Apache-2.0
// pairsub writer: one tile per DRAM write, wait for it (1 request in flight).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_y = tt::CBIndex::c_2;
    const uint32_t bytes = get_tile_size(cb_y);
    constexpr auto y_args = TensorAccessorArgs<0>();
    const auto Y = TensorAccessor(y_args, y_addr, bytes);
    for (uint32_t i = first; i < first + count; ++i) {
        cb_wait_front(cb_y, 1);
        noc_async_write_tile(i, Y, get_read_ptr(cb_y));
        noc_async_write_barrier();
        cb_pop_front(cb_y, 1);
    }
}
