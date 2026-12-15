// SPDX-License-Identifier: Apache-2.0
// pairmul compute: y = a * b, one tile at a time (mul_tiles + pack_tile).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
void kernel_main() {
    uint32_t n = get_arg_val<uint32_t>(0);
    constexpr auto cba = tt::CBIndex::c_0, cbb = tt::CBIndex::c_1, cbo = tt::CBIndex::c_16;
    compute_kernel_hw_startup(cba, cbb, cbo);
    mul_init(cba, cbb);
    for (uint32_t t = 0; t < n; t++) {
        cb_wait_front(cba, 1); cb_wait_front(cbb, 1);
        tile_regs_acquire();
        mul_tiles(cba, cbb, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cbo, 1); pack_tile(0, cbo); cb_push_back(cbo, 1);
        tile_regs_release();
        cb_pop_front(cba, 1); cb_pop_front(cbb, 1);
    }
}
