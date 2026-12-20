// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "internal/tt-1xx/cache.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"

static inline void issue(const volatile uint32_t* image, uint32_t op) {
    const volatile uint32_t* program = image + image[2 * op];
    uint32_t size = image[2 * op + 1];
    while (size >= 8) {
#pragma GCC unroll 8
        for (unsigned j = 0; j < 8; ++j) ckernel::instrn_buffer[0] = program[j];
        program += 8;
        size -= 8;
    }
    while (size--) ckernel::instrn_buffer[0] = *program++;
}

static __attribute__((noinline)) void run_sfpu(const volatile uint32_t* image, uint32_t op) {
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
    _llk_math_eltwise_sfpu_start_(0);
    issue(image, op);
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    bool copy_ready = true;
#ifdef TRISC_MATH
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
#endif
    cb_wait_front(6, pages);
    const uint32_t image_address = get_tile_address(6, 0);
#ifdef TRISC_MATH
    invalidate_l1_cache();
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
        const bool a = cmd & (1 << 8);
        const uint32_t op = cmd & 255;
        if (a) cb_wait_front(0, 1);
        cb_reserve_back(16, 1);
        if (a && !copy_ready) {
            copy_init(0);
            copy_ready = true;
        }
        tile_regs_acquire();
        if (a) copy_tile(0, 0, 0);
        if (op == 8 || op == 9) {
            const uint32_t pass0 = (op == 8) ? 0u : 2u;
            const uint32_t pass1 = (op == 8) ? 1u : 3u;
#ifdef TRISC_MATH
            run_sfpu(image, pass0);
#endif
            transpose_dest_init<true, false>();
            transpose_dest<true, false>(0);
            copy_ready = false;
#ifdef TRISC_MATH
            run_sfpu(image, pass1);
#endif
        } else if (op == 7) {
#ifdef TRISC_MATH
            run_sfpu(image, 4u);
            run_sfpu(image, 6u);
            run_sfpu(image, 5u);
#endif
        } else {
#ifdef TRISC_MATH
            run_sfpu(image, op);
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
        if (a) cb_pop_front(0, 1);
    }
    cb_pop_front(6, pages);
}
