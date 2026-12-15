// SPDX-License-Identifier: Apache-2.0
// pairsub reader (our kernel, not in tt-metal/ttnn): for every output tile reserve one slot of A and one of B,
// issue both DRAM reads, wait once (2 requests in flight), push both.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0), b_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_a = tt::CBIndex::c_0, cb_b = tt::CBIndex::c_1;
    const uint32_t bytes = get_tile_size(cb_a);
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto A = TensorAccessor(a_args, a_addr, bytes);
    const auto B = TensorAccessor(b_args, b_addr, bytes);
    for (uint32_t i = first; i < first + count; ++i) {
        cb_reserve_back(cb_a, 1);
        cb_reserve_back(cb_b, 1);
        noc_async_read_tile(i, A, get_write_ptr(cb_a));
        noc_async_read_tile(i, B, get_write_ptr(cb_b));
        noc_async_read_barrier();
        cb_push_back(cb_a, 1);
        cb_push_back(cb_b, 1);
    }
}
