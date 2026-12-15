// SPDX-License-Identifier: Apache-2.0
// nocx, floor reference: the program occupies the same cores but moves nothing; T no-ops per iteration.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t T = get_arg_val<uint32_t>(0), iters = get_arg_val<uint32_t>(1);
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t t = 0; t < T; t++) { asm volatile("nop"); }
    }
}
