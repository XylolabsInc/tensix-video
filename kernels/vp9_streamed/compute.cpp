// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
#pragma GCC optimize ("Os")
#endif
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "risc_common.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
static __attribute__((noinline, noclone)) void issue(const volatile uint32_t* image, uint32_t entry,
                                                     uint32_t repeat = 1, uint32_t vector = 0) {
    const uint32_t length = image[entry + 1];
    const volatile uint32_t* code = image + image[entry] + vector * length;
    uint32_t count = length * repeat;
    // The FIFO consumes these words in program order. Amortize the TRISC
    // address update and loop branch across eight consecutive issue slots.
    while (count >= 8) {
#pragma GCC unroll 8
        for (unsigned j = 0; j < 8; ++j) ckernel::instrn_buffer[0] = code[j];
        code += 8;
        count -= 8;
    }
    while (count--) ckernel::instrn_buffer[0] = *code++;
}
#endif
#include "codec_state.h"

void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    constexpr uint32_t extra_dir = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    MATH((codec_vector_init()));
    cb_wait_front(2, pages);
    const uint32_t address = get_tile_address(2, 0);
    MATH((invalidate_l1_cache()));
    const auto* image = reinterpret_cast<const volatile uint32_t*>(address);
    for (;;) {
        cb_wait_front(4, 1);
        UNPACK((invalidate_l1_cache()));
        asm volatile("fence" ::: "memory");
        // UNPACK broadcasts the command to MATH and PACK through the mailbox.
        const uint32_t command = read_tile_value(4, 0, 0);
        cb_pop_front(4, 1);
        if (command == 0xffffffff) break;
        if (command & 0x7000) {
            const bool mc = command & 0x6000;
            const bool average = mc && (command & 0x800);
            cb_wait_front(0, 1);
            if (average) cb_wait_front(1, 1);
            cb_reserve_back(25, 1);
            tile_regs_acquire();
            copy_tile(0, 0, 0);
            if (average) copy_tile(1, 0, 2);
#ifdef TRISC_MATH
            _llk_math_eltwise_sfpu_start_(0);
            if (mc) {
                constexpr uint32_t dir = get_compile_time_arg_val(3);
                if (command & 0x4000) {
                    const uint32_t filter = (command >> 9) & 3;
                    uint32_t phases = command >> 16;
                    for (uint32_t k = 0; k < (command & 3); ++k, phases >>= 4) {
                        const uint32_t vector = 8 * k;
                        issue(image, dir + 2 * (16 * filter + (phases & 15)), 1, vector);
                        if (average) issue(image, dir + 128, 1, vector);
                    }
                } else {
                    issue(image, dir + 2*((command >> 5) & 63), command & 31);
                    if (average) issue(image, dir + 128, command & 31);
                }
            } else {
                constexpr uint32_t dir = get_compile_time_arg_val(2);
                issue(image, dir + 2*(command & 3));
#if VP9_STAGE >= 3
                if (command & 4) issue(image, dir + 6 + 2*(command & 3));
#endif
            }
            _llk_math_eltwise_sfpu_done_();
#endif
            tile_regs_commit();
            tile_regs_wait();
            if (mc) pack_tile(1, 25);
            else pack_tile(2, 25);
            tile_regs_release();
            cb_push_back(25, 1);
            cb_pop_front(0, 1);
            if (average) cb_pop_front(1, 1);
            continue;
        }
        const uint32_t key = command & 15, tx = (command >> 4) & 3;
        const uint32_t family = (command >> 6) & 3;
        const bool dc_only = command & 512;
        const uint32_t passes = dc_only ? 2 : (command & 256) ? 3 : 1;
        for (uint32_t pass = family == 3 ? 1 : 0; pass < passes; ++pass) {
            const uint32_t dest = pass == 0 ? 25 : pass == 1 && !dc_only ? 24 : 16;
            const bool three_inputs = !pass && family;
            cb_wait_front(0, 1);
            cb_wait_front(1, 1);
            if (three_inputs) cb_wait_front(7, 1);
            cb_reserve_back(dest, 1);
            tile_regs_acquire();
            copy_tile(0, 0, 0);
            copy_tile(1, 0, 1);
            if (three_inputs) copy_tile(7, 0, 3);
#ifdef TRISC_MATH
            _llk_math_eltwise_sfpu_start_(0);
            if (pass == 0) {
                issue(image, extra_dir + 8 * tx + 2 * family);
            } else if (dc_only) {
                issue(image, get_compile_time_arg_val(4) + 2*tx);
            } else if (pass == 1) {
                issue(image, extra_dir + 8 * tx + 6);
                issue(image, 6 * key);
            } else {
                issue(image, 6 * key + 2);
                issue(image, 6 * key + 4);
            }
            _llk_math_eltwise_sfpu_done_();
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, dest);
            tile_regs_release();
            cb_push_back(dest, 1);
            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
            if (three_inputs) cb_pop_front(7, 1);
        }
    }
    cb_pop_front(2, pages);
    codec_finish();
}
