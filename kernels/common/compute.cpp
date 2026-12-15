// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#if defined(ARCH_WORMHOLE) && defined(TRISC_UNPACK) && defined(VIDEO_WH_SIM_UNPACK)
#include "ckernel.h"
// The release closes a direct-to-DEST copy by zeroing a discarded SrcA row.
// ttsim implements the SrcA bank clear. The SFPU only reads DEST in this kernel.
#pragma push_macro("TT_UNPACR")
#undef TT_UNPACR
#define TT_UNPACR(src, address, inc, context, counter, thread, valid, rare, zero, autoinc, row, flush, last) \
    do { \
        static_assert((src) == SrcA && (valid) == 0 && (zero) == 1); \
        TTI_UNPACR_NOP(src, p_unpacr_nop::UNP_ZEROSRC); \
    } while (false)
#include "cunpack_common.h"
#pragma pop_macro("TT_UNPACR")
#endif

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#endif

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t program_cb = get_compile_time_arg_val(0);
    constexpr uint32_t program_pages = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
#if defined(TRISC_MATH) && defined(ARCH_WORMHOLE)
    addr_mod_t{.srca={.incr=0},.srcb={.incr=0},.dest={.incr=0}}.set(ADDR_MOD_3);
#endif
    cb_wait_front(program_cb, program_pages);
    uint32_t image_addr = get_tile_address(program_cb, 0);
    for (;;) {
        cb_wait_front(4, 1);
        uint32_t op = read_tile_value(4, 0, 0);
        cb_pop_front(4, 1);
        if (op == 0xffffffffu) break;
        uint32_t output = (op >> 16) & 31;
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        if (op & (1u << 24)) {
            cb_wait_front(1, 1);
            copy_tile(1, 0, 1);
            cb_pop_front(1, 1);
        }
        cb_pop_front(0, 1);
#ifdef TRISC_MATH
        auto *image = reinterpret_cast<volatile uint32_t *>(image_addr);
        uint32_t index = 2 * (op & 65535);
        auto *pc = image + image[index];
        uint32_t length = image[index+1];
        _llk_math_eltwise_sfpu_start_(0);
        for (uint32_t i=0; i<length; ++i) ckernel::instrn_buffer[0] = pc[i];
        _llk_math_eltwise_sfpu_done_();
#endif
        tile_regs_commit();
        cb_reserve_back(output, 1);
        tile_regs_wait();
        pack_tile(0, output);
        tile_regs_release();
        cb_push_back(output, 1);
    }
    cb_pop_front(program_cb, program_pages);
}
