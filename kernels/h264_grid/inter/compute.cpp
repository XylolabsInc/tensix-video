// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "risc_common.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"

static inline void issue(const volatile uint32_t* image, uint32_t op) {
    const volatile uint32_t* program = image + image[2 * op];
    const uint32_t size = image[2 * op + 1];
    for (uint32_t i = 0; i < size; ++i) {
        ckernel::instrn_buffer[0] = program[i];
    }
}
#endif

void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    constexpr uint32_t deblock = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
#ifdef TRISC_MATH
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
#endif
    cb_wait_front(6, pages);
    const uint32_t image_address = get_tile_address(6, 0);
    MATH((invalidate_l1_cache()));
#ifdef TRISC_MATH
    const auto* image = reinterpret_cast<const volatile uint32_t*>(image_address);
#endif
    for (;;) {
        cb_wait_front(4, 1);
        UNPACK((invalidate_l1_cache()));
        asm volatile("fence" ::: "memory");
        const uint32_t cmd = read_tile_value(4, 0, 0);
        cb_pop_front(4, 1);
        if (cmd == 0xffffffff) {
            break;
        }
        const bool b = cmd & (1 << 9), c = cmd & (1 << 10), r = cmd & (1 << 11);
        cb_wait_front(0, 1);
        if (b) cb_wait_front(1, 1);
        if (c) cb_wait_front(2, 1);
        if (r) cb_wait_front(7, 1);
        cb_reserve_back(16, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        if (b) copy_tile(1, 0, 1);
        if (c) copy_tile(2, 0, 2);
        if (r) copy_tile(7, 0, 3);
#ifdef TRISC_MATH
        _llk_math_eltwise_sfpu_start_(0);
        const uint32_t op = cmd & 255;
        if (op == deblock) {
            const uint32_t edges = (cmd >> 12) & 15;
            for (uint32_t e = 0; e < 4; ++e) {
                if (edges & (1 << e)) issue(image, deblock + (e == 0 && (cmd & (1 << 16)) ? 4 : e));
            }
        } else {
            issue(image, op);
        }
        _llk_math_eltwise_sfpu_done_();
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
        cb_pop_front(0, 1);
        if (b) cb_pop_front(1, 1);
        if (c) cb_pop_front(2, 1);
        if (r) cb_pop_front(7, 1);
    }
    cb_pop_front(6, pages);
}
