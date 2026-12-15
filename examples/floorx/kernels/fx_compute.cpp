// SPDX-License-Identifier: Apache-2.0
// floorx, compute (unpack, math, pack TRISCs): N no-ops per iteration, `iters` iterations, no tile operation. busy = 0: return.
#include <cstdint>
#include "api/compute/common.h"
void kernel_main() {
    const uint32_t N = get_arg_val<uint32_t>(0), iters = get_arg_val<uint32_t>(1), busy = get_arg_val<uint32_t>(2);
    if (!busy) { return; }
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < N; t++) { asm volatile("nop"); }
    }
}
