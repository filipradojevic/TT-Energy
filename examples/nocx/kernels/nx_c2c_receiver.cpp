// SPDX-License-Identifier: Apache-2.0
// nocx, path P3 receiver: waits for each "tiles arrived" signal of its sender (one-way semaphore, code S1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t chunks = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(1)));
    for (uint32_t c = 1; c <= chunks; c++) { noc_semaphore_wait_min(sem, c); }
    noc_semaphore_set(sem, 0);
}
