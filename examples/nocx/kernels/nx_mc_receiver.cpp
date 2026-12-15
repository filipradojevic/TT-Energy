// SPDX-License-Identifier: Apache-2.0
// nocx, path P4 receiver: per block it reports "buffer free" to the sender and waits for "tiles arrived" (code S2).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t sx = get_arg_val<uint32_t>(0), sy = get_arg_val<uint32_t>(1), blocks = get_arg_val<uint32_t>(2);
    const uint32_t ready = get_semaphore(get_arg_val<uint32_t>(3));
    volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(4)));
    const uint64_t sender_ready = get_noc_addr(sx, sy, ready);
    for (uint32_t b = 0; b < blocks; b++) {
        noc_semaphore_set(valid_ptr, 0);
        noc_semaphore_inc(sender_ready, 1);
        noc_semaphore_wait(valid_ptr, 1);
    }
    noc_async_atomic_barrier();
}
