// SPDX-License-Identifier: Apache-2.0
// floorx, data-movement processor: N no-ops per iteration, `iters` iterations, nothing moved. busy = 0: return at once.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t N = get_arg_val<uint32_t>(0), iters = get_arg_val<uint32_t>(1), busy = get_arg_val<uint32_t>(2);
    if (!busy) { return; }
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < N; t++) { asm volatile("nop"); }
    }
}
