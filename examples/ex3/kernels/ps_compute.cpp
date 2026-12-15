// SPDX-License-Identifier: Apache-2.0
// pairsub compute: y = a - b, one tile per step (sub_tiles on the FPU, then pack).
// with DO_ABS defined (our absdiff kernel): y = |a - b| (sub_tiles on the FPU, abs_tile on the SFPU, then pack).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr auto cb_a = tt::CBIndex::c_0, cb_b = tt::CBIndex::c_1, cb_y = tt::CBIndex::c_2;
    compute_kernel_hw_startup(cb_a, cb_b, cb_y);
    sub_init(cb_a, cb_b);
#ifdef DO_ABS
    abs_tile_init();
#endif
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_a, 1);
        cb_wait_front(cb_b, 1);
        cb_reserve_back(cb_y, 1);
        tile_regs_acquire();
        sub_tiles(cb_a, cb_b, 0, 0, 0);
#ifdef DO_ABS
        abs_tile(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();
        cb_push_back(cb_y, 1);
        cb_pop_front(cb_a, 1);
        cb_pop_front(cb_b, 1);
    }
}
