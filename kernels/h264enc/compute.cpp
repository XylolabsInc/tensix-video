// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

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

template<unsigned V2, unsigned V1, unsigned P0, unsigned Q0, unsigned ASlot, unsigned Out1>
void normal_side1() {
    vInt dp1 = 0;
    {
        vInt p0 = dst_reg[P0];
        vInt q0 = dst_reg[Q0];
        vInt mean = (p0 + q0 + 1) >> 1;
        vInt v2 = dst_reg[V2];
        vInt v1 = dst_reg[V1];
        dp1 = (v2 + mean - v1 - v1) >> 1;
    }
    {
        vInt tc0 = dst_reg[61];
        vInt ntc0 = -tc0;
        v_if(dp1 < ntc0) { dp1 = ntc0; } v_endif;
        v_if(dp1 > tc0) { dp1 = tc0; } v_endif;
    }
    {
        vInt cond = dst_reg[62];
        vInt bsv = dst_reg[60];
        v_if(bsv > 3) { cond = 0; } v_endif;
        vInt a = dst_reg[ASlot];
        cond += a;
        vInt nv1 = dst_reg[V1];
        nv1 += dp1;
        vInt out = dst_reg[Out1];
        v_if(cond > 1) { out = nv1; } v_endif;
        dst_reg[Out1] = out;
    }
}

template<unsigned V3, unsigned V2, unsigned V1, unsigned V0,
         unsigned T0, unsigned T1, unsigned ASlot,
         unsigned Out0, unsigned Out1, unsigned Out2>
void strong_side() {
    vInt strong = dst_reg[62];
    {
        vInt bsv = dst_reg[60];
        v_if(bsv < 4) { strong = 0; } v_endif;
    }
    vInt wide = dst_reg[63];
    {
        vInt a = dst_reg[ASlot];
        wide += a;
    }
    {
        vInt s0 = dst_reg[V1];
        s0 = s0 + s0;
        { vInt t = dst_reg[V0]; s0 += t; }
        { vInt t = dst_reg[T1]; s0 += t; }
        s0 = (s0 + 2) >> 2;
        vInt w0 = dst_reg[V2];
        { vInt t = dst_reg[V1]; w0 += t; w0 += t; }
        { vInt t = dst_reg[V0]; w0 += t; w0 += t; }
        { vInt t = dst_reg[T0]; w0 += t; w0 += t; }
        { vInt t = dst_reg[T1]; w0 += t; }
        w0 = (w0 + 4) >> 3;
        v_if(wide > 1) { s0 = w0; } v_endif;
        vInt res = dst_reg[Out0];
        v_if(strong > 0) { res = s0; } v_endif;
        dst_reg[Out0] = res;
    }
    vInt sw = strong + wide;
    {
        vInt w1 = dst_reg[V2];
        { vInt t = dst_reg[V1]; w1 += t; }
        { vInt t = dst_reg[V0]; w1 += t; }
        { vInt t = dst_reg[T0]; w1 += t; }
        w1 = (w1 + 2) >> 2;
        vInt res = dst_reg[Out1];
        v_if(sw > 2) { res = w1; } v_endif;
        dst_reg[Out1] = res;
    }
    {
        vInt w2 = dst_reg[V3];
        w2 = w2 + w2;
        { vInt t = dst_reg[V2]; w2 += t; w2 += t; w2 += t; }
        { vInt t = dst_reg[V1]; w2 += t; }
        { vInt t = dst_reg[V0]; w2 += t; }
        { vInt t = dst_reg[T0]; w2 += t; }
        w2 = (w2 + 4) >> 3;
        vInt res = dst_reg[Out2];
        v_if(sw > 2) { res = w2; } v_endif;
        dst_reg[Out2] = res;
    }
}

template<unsigned Edge>
void deblock_edge() {
    constexpr unsigned s = 4 * Edge;
    constexpr unsigned b1 = 32 + 7 * Edge;
    {
        vInt bs = 0;
        {
            vInt pr = dst_reg[b1 + 1];
            vInt qr = dst_reg[b1 + 2];
            vInt dref = pr - qr;
            v_if(dref < 0) { dref = -dref; } v_endif;
            v_if(dref > 0) { bs = 1; } v_endif;
        }
        {
            vInt dx = dst_reg[b1 + 5];
            v_if(dx < 0) { dx = -dx; } v_endif;
            v_if(dx > 3) { bs = 1; } v_endif;
        }
        {
            vInt dy = dst_reg[b1 + 6];
            v_if(dy < 0) { dy = -dy; } v_endif;
            v_if(dy > 3) { bs = 1; } v_endif;
        }
        {
            vInt nz = dst_reg[b1 + 3];
            vInt qz = dst_reg[b1 + 4];
            nz += qz;
            v_if(nz > 0) { bs = 2; } v_endif;
        }
        {
            vInt pr = dst_reg[b1 + 1];
            vInt qr = dst_reg[b1 + 2];
            vInt intra = 0;
            v_if(pr < 0) { intra = 1; } v_endif;
            v_if(qr < 0) { intra = 1; } v_endif;
            vInt active = dst_reg[b1 + 0];
            vInt ibs = 3;
            v_if(active > 1) { ibs = 4; } v_endif;
            v_if(intra > 0) { bs = ibs; } v_endif;
            v_if(active < 1) { bs = 0; } v_endif;
        }
        dst_reg[60] = bs;
        vInt tc0 = dst_reg[22];
        {
            vInt tc2v = dst_reg[23];
            v_if(bs > 1) { tc0 = tc2v; } v_endif;
        }
        {
            vInt tc3v = dst_reg[24];
            v_if(bs > 2) { tc0 = tc3v; } v_endif;
        }
        dst_reg[61] = tc0;
    }
    {
        vInt pass = 1;
        {
            vInt bsv = dst_reg[60];
            v_if(bsv < 1) { pass = 0; } v_endif;
        }
        {
            vInt p0 = dst_reg[s + 3];
            vInt q0 = dst_reg[s + 4];
            vInt d0 = p0 - q0;
            v_if(d0 < 0) { d0 = -d0; } v_endif;
            vInt al = dst_reg[20];
            vInt al_m1 = al - 1;
            v_if(d0 > al_m1) { pass = 0; } v_endif;
            vInt thresh = (al >> 2) + 2;
            vInt close = 0;
            v_if(d0 < thresh) { close = 1; } v_endif;
            dst_reg[63] = close;
        }
        {
            vInt p1 = dst_reg[s + 2];
            vInt p0 = dst_reg[s + 3];
            vInt d1 = p1 - p0;
            v_if(d1 < 0) { d1 = -d1; } v_endif;
            vInt be = dst_reg[21];
            vInt be_m1 = be - 1;
            v_if(d1 > be_m1) { pass = 0; } v_endif;
        }
        {
            vInt q1 = dst_reg[s + 5];
            vInt q0 = dst_reg[s + 4];
            vInt d1 = q1 - q0;
            v_if(d1 < 0) { d1 = -d1; } v_endif;
            vInt be = dst_reg[21];
            vInt be_m1 = be - 1;
            v_if(d1 > be_m1) { pass = 0; } v_endif;
        }
        dst_reg[62] = pass;
    }
    {
        vInt p2 = dst_reg[s + 1];
        vInt p0 = dst_reg[s + 3];
        vInt dp = p2 - p0;
        v_if(dp < 0) { dp = -dp; } v_endif;
        vInt be = dst_reg[21];
        vInt ap = 0;
        v_if(dp < be) { ap = 1; } v_endif;
        vInt ch = dst_reg[25];
        v_if(ch > 0) { ap = 0; } v_endif;
        dst_reg[b1 + 0] = ap;
    }
    {
        vInt q2 = dst_reg[s + 6];
        vInt q0 = dst_reg[s + 4];
        vInt dq = q2 - q0;
        v_if(dq < 0) { dq = -dq; } v_endif;
        vInt be = dst_reg[21];
        vInt aq = 0;
        v_if(dq < be) { aq = 1; } v_endif;
        vInt ch = dst_reg[25];
        v_if(ch > 0) { aq = 0; } v_endif;
        dst_reg[b1 + 1] = aq;
    }
    for (unsigned k = 0; k < 6; ++k) {
        vInt v = dst_reg[s + 1 + k];
        dst_reg[26 + k] = v;
    }
    {
        vInt delta = 0;
        {
            vInt p0 = dst_reg[s + 3];
            vInt q0 = dst_reg[s + 4];
            vInt d = q0 - p0;
            d = d + d;
            d = d + d;
            { vInt p1 = dst_reg[s + 2]; d += p1; }
            { vInt q1 = dst_reg[s + 5]; d -= q1; }
            delta = (d + 4) >> 3;
        }
        {
            vInt tc = dst_reg[61];
            { vInt t = dst_reg[b1 + 0]; tc += t; }
            { vInt t = dst_reg[b1 + 1]; tc += t; }
            { vInt t = dst_reg[25]; tc += t; }
            vInt ntc = -tc;
            v_if(delta < ntc) { delta = ntc; } v_endif;
            v_if(delta > tc) { delta = tc; } v_endif;
        }
        vInt normal = dst_reg[62];
        {
            vInt bsv = dst_reg[60];
            v_if(bsv > 3) { normal = 0; } v_endif;
        }
        {
            vInt pn = dst_reg[s + 3];
            pn += delta;
            v_if(pn < 0) { pn = 0; }
            v_elseif(pn > 255) { pn = 255; } v_endif;
            vInt out_p0 = dst_reg[28];
            v_if(normal > 0) { out_p0 = pn; } v_endif;
            dst_reg[28] = out_p0;
        }
        {
            vInt qn = dst_reg[s + 4];
            qn -= delta;
            v_if(qn < 0) { qn = 0; }
            v_elseif(qn > 255) { qn = 255; } v_endif;
            vInt out_q0 = dst_reg[29];
            v_if(normal > 0) { out_q0 = qn; } v_endif;
            dst_reg[29] = out_q0;
        }
    }
    normal_side1<s + 1, s + 2, s + 3, s + 4, b1 + 0, 27>();
    normal_side1<s + 6, s + 5, s + 3, s + 4, b1 + 1, 30>();
    strong_side<s + 0, s + 1, s + 2, s + 3, s + 4, s + 5, b1 + 0, 28, 27, 26>();
    strong_side<s + 7, s + 6, s + 5, s + 4, s + 3, s + 2, b1 + 1, 29, 30, 31>();
    for (unsigned k = 0; k < 6; ++k) {
        vInt v = dst_reg[26 + k];
        dst_reg[s + 1 + k] = v;
    }
}

void deblock_edges() {
    _llk_math_eltwise_sfpu_start_(0);
    deblock_edge<0>();
    deblock_edge<1>();
    deblock_edge<2>();
    deblock_edge<3>();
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
        case tile_deblock:
            MATH((deblock_edges()));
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
