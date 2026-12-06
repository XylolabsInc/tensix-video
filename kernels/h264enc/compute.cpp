// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "api/compute/common.h"
#include "api/compute/add_int_sfpu.h"
#include "api/compute/binary_shift.h"
#include "api/compute/cb_api.h"
#include "api/compute/mul_int_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/sub_int_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "pixels.hpp"
#include "tile_layout.hpp"

#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#endif

using namespace ckernel;
using namespace h264enc;

#ifdef TRISC_MATH
namespace {
using sfpi::dst_reg;
using sfpi::vInt;

template<bool Inverse, bool Columns>
void butterfly() {
    for (unsigned line = 0; line < 4; ++line) {
        vInt x[4], y[4];
        for (unsigned i = 0; i < 4; ++i)
            x[i] = dst_reg[Columns ? 4 * i + line : 4 * line + i];
        if constexpr (Inverse)
            inverse_line(x, y, [](const vInt &v) { return v >> 1; });
        else
            forward_line(x, y);
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned pos = Columns ? 4 * i + line : 4 * line + i;
            if constexpr (Inverse && Columns)
                dst_reg[pos] = (y[i] + 32) >> 6;
            else
                dst_reg[pos] = y[i];
        }
    }
}

template<bool Inverse>
void transform4() {
    _llk_math_eltwise_sfpu_start_(0);
    butterfly<Inverse, false>();
    butterfly<Inverse, true>();
    _llk_math_eltwise_sfpu_done_();
}

void sad(unsigned groups) {
    _llk_math_eltwise_sfpu_start_(0);
    vInt sum = 0;
    for (unsigned i = 0; i < groups; ++i) {
        vInt v = dst_reg[i];
        v_if(v < 0) { v = -v; } v_endif;
        sum += v;
    }
    dst_reg[0] = sum;
    _llk_math_eltwise_sfpu_done_();
}

void clip_samples() {
    _llk_math_eltwise_sfpu_start_(0);
    for (unsigned i = 0; i < 16; ++i) {
        vInt sample = dst_reg[i];
        v_if(sample < 0) { sample = 0; }
        v_elseif(sample > 255) { sample = 255; } v_endif;
        dst_reg[i] = sample;
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, result_cb);
    copy_init(0);
    add_int_tile_init();
    sub_int_tile_init();
    mul_int_tile_init<DataFormat::Int32>();
    for (;;) {
        cb_wait_front(control_cb, 1);
        const unsigned command = read_tile_value(control_cb, 0, 0);
        cb_pop_front(control_cb, 1);
        const auto op = Operation(command & 255);
        if (op == tile_end)
            break;
        tile_regs_acquire();
        for (unsigned i = 0; i < inputs(op); ++i) {
            cb_wait_front(i, 1);
            copy_tile(i, 0, i);
            cb_pop_front(i, 1);
        }
        switch (op) {
        case tile_sad:
            sub_int_tile<DataFormat::Int32>(0, 1, 0);
            MATH((sad(command >> 8)));
            break;
        case tile_forward:
            sub_int_tile<DataFormat::Int32>(0, 1, 0);
            MATH((transform4<false>()));
            break;
        case tile_quantize:
            mul_int_tile<DataFormat::Int32>(0, 1, 0);
            add_int_tile<DataFormat::Int32>(0, 2, 0);
            binary_right_shift_tile<DataFormat::Int32>(0, 3, 0);
            break;
        case tile_scale:
            mul_int_tile<DataFormat::Int32>(0, 1, 0);
            break;
        case tile_inverse:
            MATH((transform4<true>()));
            add_int_tile<DataFormat::Int32>(0, 1, 0);
            MATH((clip_samples()));
            break;
        default:
            break;
        }
        tile_regs_commit();
        cb_reserve_back(result_cb, 1);
        tile_regs_wait();
        pack_tile(0, result_cb);
        tile_regs_release();
        cb_push_back(result_cb, 1);
    }
}
