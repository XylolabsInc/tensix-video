// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "risc_common.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
static inline void issue(const volatile uint32_t* image, uint32_t entry) {
    const volatile uint32_t* code = image + image[entry];
    uint32_t count = image[entry + 1];
    while (count >= 8) {
#pragma GCC unroll 8
        for (unsigned j = 0; j < 8; ++j) ckernel::instrn_buffer[0] = code[j];
        code += 8;
        count -= 8;
    }
    while (count--) ckernel::instrn_buffer[0] = *code++;
}
static inline void run_sfpu(const volatile uint32_t* image, uint32_t entry) {
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
    _llk_math_eltwise_sfpu_start_(0);
    issue(image, entry);
    _llk_math_eltwise_sfpu_done_();
}
#endif
#include "codec_state.h"

void kernel_main() {
    constexpr uint32_t code_pages = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    bool copy_ready = true;
    MATH((codec_vector_init()));
    cb_wait_front(2, code_pages);
    cb_wait_front(1, 1);
    const uint32_t address = get_tile_address(2, 0);
    MATH((invalidate_l1_cache()));
    const auto* image = reinterpret_cast<const volatile uint32_t*>(address);
    for (;;) {
        cb_wait_front(4, 1);
        UNPACK((invalidate_l1_cache()));
        asm volatile("fence" ::: "memory");
        const uint32_t command = read_tile_value(4, 0, 0);
        cb_pop_front(4, 1);
        if (command == 0xffffffffu) break;
        const bool dual = (command & 4u) != 0u;
        const uint32_t r_adst = (command >> 1) & 1u;
        const uint32_t c_adst = command & 1u;
        cb_wait_front(0, 1);
        cb_reserve_back(16, 1);
        if (!copy_ready) {
            copy_init(0);
            copy_ready = true;
        }
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(1, 0, 1);
        MATH((run_sfpu(image, 2u * (0u + r_adst))));
        if (dual) MATH((run_sfpu(image, 16u)));
        transpose_dest_init<true, false>();
        transpose_dest<true, false>(0);
        copy_ready = false;
        MATH((run_sfpu(image, 2u * (2u + c_adst))));
        if (dual) MATH((run_sfpu(image, 18u)));
        transpose_dest<true, false>(0);
        MATH((run_sfpu(image, 2u * (4u + r_adst))));
        if (dual) MATH((run_sfpu(image, 20u)));
        transpose_dest<true, false>(0);
        MATH((run_sfpu(image, 2u * (6u + c_adst))));
        if (dual) MATH((run_sfpu(image, 22u)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(2, 16);
        tile_regs_release();
        cb_push_back(16, 1);
        cb_pop_front(0, 1);
    }
    cb_pop_front(1, 1);
    cb_pop_front(2, code_pages);
    codec_finish();
}
