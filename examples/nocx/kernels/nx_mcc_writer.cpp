// SPDX-License-Identifier: Apache-2.0
// nocx mode mccopy, writer of every core: writes T tiles per iteration from its own L1 buffer (random data, loaded once)
// to a DRAM-interleaved tensor, BLK writes before one barrier. Runs on RISCV_1 / NoC1 next to the reader or receiver.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t BLK = get_arg_val<uint32_t>(0), T = get_arg_val<uint32_t>(1), iters = get_arg_val<uint32_t>(2), tb = get_arg_val<uint32_t>(3);
    const uint32_t out_dram = get_arg_val<uint32_t>(4), nout = get_arg_val<uint32_t>(5), first = get_arg_val<uint32_t>(6);
    const uint32_t src_dram = get_arg_val<uint32_t>(7);
    constexpr uint32_t cb_w = tt::CBIndex::c_2;
    const uint32_t l1 = get_read_ptr(cb_w);
    constexpr auto oargs = TensorAccessorArgs<0>();
    const auto d = TensorAccessor(oargs, out_dram, tb);
    {   // random data: BLK tiles from the source tensor into the write buffer, once
        constexpr auto sargs = TensorAccessorArgs<oargs.next_compile_time_args_offset()>();
        const auto s = TensorAccessor(sargs, src_dram, tb);
        for (uint32_t j = 0; j < BLK; j++) { noc_async_read_tile(j, s, l1 + j * tb); }
        noc_async_read_barrier();
    }
    uint32_t page = first;
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < T; t += BLK) {
            for (uint32_t j = 0; j < BLK; j++) { noc_async_write_tile(page, d, l1 + j * tb); page = (page + 1 == nout) ? 0 : page + 1; }
            noc_async_write_barrier();
        }
    }
}
