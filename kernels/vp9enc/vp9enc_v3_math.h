// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* VP9 v0.7 §§8.5, 8.7.1-8.7.2 exact 8x8 & 16x16 DCT/ADST + TM_PRED. */
#ifndef VP9ENC_V3_MATH_H
#define VP9ENC_V3_MATH_H

#include <stdint.h>
#include "vp9enc_math.h"

#define VP9_TM_PRED 9u

static inline int32_t vp9v3_r14(int32_t x) { return (x + 8192) >> 14; }

static inline void vp9v3_idct8_1d(const int32_t in[8], int32_t out[8]) {
    int32_t x[8];
    for (int i = 0; i < 8; ++i) x[i] = in[i];
    { int32_t td = vp9v3_r14(x[0] * 11585 - x[4] * 11585), te = vp9v3_r14(x[0] * 11585 + x[4] * 11585); x[4] = td; x[0] = te; }
    { int32_t td = vp9v3_r14(x[2] * 6270 - x[6] * 15137), te = vp9v3_r14(x[2] * 15137 + x[6] * 6270); x[2] = td; x[6] = te; }
    { int32_t t0 = x[0] + x[6], t1 = x[0] - x[6]; x[0] = t0; x[6] = t1; }
    { int32_t t0 = x[4] + x[2], t1 = x[4] - x[2]; x[4] = t0; x[2] = t1; }
    { int32_t td = vp9v3_r14(x[1] * 3196 - x[7] * 16069), te = vp9v3_r14(x[1] * 16069 + x[7] * 3196); x[1] = td; x[7] = te; }
    { int32_t td = vp9v3_r14(x[5] * 13623 - x[3] * 9102), te = vp9v3_r14(x[5] * 9102 + x[3] * 13623); x[5] = td; x[3] = te; }
    { int32_t t0 = x[1] + x[5], t1 = x[1] - x[5]; x[1] = t0; x[5] = t1; }
    { int32_t t0 = x[7] + x[3], t1 = x[7] - x[3]; x[7] = t0; x[3] = t1; }
    { int32_t td = vp9v3_r14(x[3] * 11585 - x[5] * 11585), te = vp9v3_r14(x[3] * 11585 + x[5] * 11585); x[5] = td; x[3] = te; }
    { int32_t t0 = x[0] + x[7], t1 = x[0] - x[7]; x[0] = t0; x[7] = t1; }
    { int32_t t0 = x[4] + x[3], t1 = x[4] - x[3]; x[4] = t0; x[3] = t1; }
    { int32_t t0 = x[2] + x[5], t1 = x[2] - x[5]; x[2] = t0; x[5] = t1; }
    { int32_t t0 = x[6] + x[1], t1 = x[6] - x[1]; x[6] = t0; x[1] = t1; }
    out[0] = x[0];
    out[1] = x[4];
    out[2] = x[2];
    out[3] = x[6];
    out[4] = x[1];
    out[5] = x[5];
    out[6] = x[3];
    out[7] = x[7];
}
static inline void vp9v3_fdct8_1d(const int32_t in[8], int32_t out[8]) {
    int32_t x[8];
    x[0] = in[0];
    x[4] = in[1];
    x[2] = in[2];
    x[6] = in[3];
    x[1] = in[4];
    x[5] = in[5];
    x[3] = in[6];
    x[7] = in[7];
    { int32_t t0 = x[6] + x[1], t1 = x[6] - x[1]; x[6] = t0; x[1] = t1; }
    { int32_t t0 = x[2] + x[5], t1 = x[2] - x[5]; x[2] = t0; x[5] = t1; }
    { int32_t t0 = x[4] + x[3], t1 = x[4] - x[3]; x[4] = t0; x[3] = t1; }
    { int32_t t0 = x[0] + x[7], t1 = x[0] - x[7]; x[0] = t0; x[7] = t1; }
    { int32_t ta = vp9v3_r14(x[5] * 11585 + x[3] * 11585), tb = vp9v3_r14(x[3] * 11585 - x[5] * 11585); x[3] = ta; x[5] = tb; }
    { int32_t t0 = x[7] + x[3], t1 = x[7] - x[3]; x[7] = t0; x[3] = t1; }
    { int32_t t0 = x[1] + x[5], t1 = x[1] - x[5]; x[1] = t0; x[5] = t1; }
    { int32_t ta = vp9v3_r14(x[5] * 13623 + x[3] * 9102), tb = vp9v3_r14(x[3] * 13623 - x[5] * 9102); x[5] = ta; x[3] = tb; }
    { int32_t ta = vp9v3_r14(x[1] * 3196 + x[7] * 16069), tb = vp9v3_r14(x[7] * 3196 - x[1] * 16069); x[1] = ta; x[7] = tb; }
    { int32_t t0 = x[4] + x[2], t1 = x[4] - x[2]; x[4] = t0; x[2] = t1; }
    { int32_t t0 = x[0] + x[6], t1 = x[0] - x[6]; x[0] = t0; x[6] = t1; }
    { int32_t ta = vp9v3_r14(x[2] * 6270 + x[6] * 15137), tb = vp9v3_r14(x[6] * 6270 - x[2] * 15137); x[2] = ta; x[6] = tb; }
    { int32_t ta = vp9v3_r14(x[4] * 11585 + x[0] * 11585), tb = vp9v3_r14(x[0] * 11585 - x[4] * 11585); x[0] = ta; x[4] = tb; }
    for (int i = 0; i < 8; ++i) out[i] = x[i];
}
static inline void vp9v3_iadst8_1d(const int32_t in[8], int32_t out[8]) {
    int32_t x[8];
    for (int i = 0; i < 8; ++i) x[i] = in[i];
    { int32_t td = x[7] * 1606 - x[0] * 16305, te = x[7] * 16305 + x[0] * 1606; x[0] = td; x[7] = te; }
    { int32_t td = x[5] * 7723 - x[2] * 14449, te = x[5] * 14449 + x[2] * 7723; x[2] = td; x[5] = te; }
    { int32_t td = x[3] * 12665 - x[4] * 10394, te = x[3] * 10394 + x[4] * 12665; x[4] = td; x[3] = te; }
    { int32_t td = x[1] * 15679 - x[6] * 4756, te = x[1] * 4756 + x[6] * 15679; x[6] = td; x[1] = te; }
    { int32_t t0 = vp9v3_r14(x[7] + x[3]), t1 = vp9v3_r14(x[7] - x[3]); x[7] = t0; x[3] = t1; }
    { int32_t t0 = vp9v3_r14(x[0] + x[4]), t1 = vp9v3_r14(x[0] - x[4]); x[0] = t0; x[4] = t1; }
    { int32_t t0 = vp9v3_r14(x[5] + x[1]), t1 = vp9v3_r14(x[5] - x[1]); x[5] = t0; x[1] = t1; }
    { int32_t t0 = vp9v3_r14(x[2] + x[6]), t1 = vp9v3_r14(x[2] - x[6]); x[2] = t0; x[6] = t1; }
    { int32_t td = x[3] * 6270 - x[4] * 15137, te = x[3] * 15137 + x[4] * 6270; x[4] = td; x[3] = te; }
    { int32_t td = x[6] * 15137 - x[1] * 6270, te = x[6] * 6270 + x[1] * 15137; x[1] = td; x[6] = te; }
    { int32_t t0 = vp9v3_r14(x[3] + x[1]), t1 = vp9v3_r14(x[3] - x[1]); x[3] = t0; x[1] = t1; }
    { int32_t t0 = x[7] + x[5], t1 = x[7] - x[5]; x[7] = t0; x[5] = t1; }
    { int32_t t0 = vp9v3_r14(x[4] + x[6]), t1 = vp9v3_r14(x[4] - x[6]); x[4] = t0; x[6] = t1; }
    { int32_t t0 = x[0] + x[2], t1 = x[0] - x[2]; x[0] = t0; x[2] = t1; }
    { int32_t td = vp9v3_r14(x[5] * 11585 - x[2] * 11585), te = vp9v3_r14(x[5] * 11585 + x[2] * 11585); x[2] = td; x[5] = te; }
    { int32_t td = vp9v3_r14(x[1] * 11585 - x[6] * 11585), te = vp9v3_r14(x[1] * 11585 + x[6] * 11585); x[6] = td; x[1] = te; }
    out[0] = x[7];
    out[1] = -x[3];
    out[2] = x[1];
    out[3] = -x[5];
    out[4] = x[2];
    out[5] = -x[6];
    out[6] = x[4];
    out[7] = -x[0];
}
static inline void vp9v3_fadst8_1d(const int32_t in[8], int32_t out[8]) {
    int32_t x[8];
    x[7] = in[0];
    x[3] = -in[1];
    x[1] = in[2];
    x[5] = -in[3];
    x[2] = in[4];
    x[6] = -in[5];
    x[4] = in[6];
    x[0] = -in[7];
    { int32_t ta = vp9v3_r14(x[6] * 11585 + x[1] * 11585), tb = vp9v3_r14(x[1] * 11585 - x[6] * 11585); x[1] = ta; x[6] = tb; }
    { int32_t ta = vp9v3_r14(x[2] * 11585 + x[5] * 11585), tb = vp9v3_r14(x[5] * 11585 - x[2] * 11585); x[5] = ta; x[2] = tb; }
    { int32_t t0 = x[0] + x[2], t1 = x[0] - x[2]; x[0] = t0; x[2] = t1; }
    { int32_t t0 = x[4] + x[6], t1 = x[4] - x[6]; x[4] = t0; x[6] = t1; }
    { int32_t t0 = x[7] + x[5], t1 = x[7] - x[5]; x[7] = t0; x[5] = t1; }
    { int32_t t0 = x[3] + x[1], t1 = x[3] - x[1]; x[3] = t0; x[1] = t1; }
    { int32_t ta = vp9v3_r14(x[1] * 15137 + x[6] * 6270), tb = vp9v3_r14(x[6] * 15137 - x[1] * 6270); x[6] = ta; x[1] = tb; }
    { int32_t ta = vp9v3_r14(x[4] * 6270 + x[3] * 15137), tb = vp9v3_r14(x[3] * 6270 - x[4] * 15137); x[3] = ta; x[4] = tb; }
    { int32_t t0 = x[2] + x[6], t1 = x[2] - x[6]; x[2] = t0; x[6] = t1; }
    { int32_t t0 = x[5] + x[1], t1 = x[5] - x[1]; x[5] = t0; x[1] = t1; }
    { int32_t t0 = x[0] + x[4], t1 = x[0] - x[4]; x[0] = t0; x[4] = t1; }
    { int32_t t0 = x[7] + x[3], t1 = x[7] - x[3]; x[7] = t0; x[3] = t1; }
    { int32_t ta = vp9v3_r14(x[6] * 15679 + x[1] * 4756), tb = vp9v3_r14(x[1] * 15679 - x[6] * 4756); x[1] = ta; x[6] = tb; }
    { int32_t ta = vp9v3_r14(x[4] * 12665 + x[3] * 10394), tb = vp9v3_r14(x[3] * 12665 - x[4] * 10394); x[3] = ta; x[4] = tb; }
    { int32_t ta = vp9v3_r14(x[2] * 7723 + x[5] * 14449), tb = vp9v3_r14(x[5] * 7723 - x[2] * 14449); x[5] = ta; x[2] = tb; }
    { int32_t ta = vp9v3_r14(x[0] * 1606 + x[7] * 16305), tb = vp9v3_r14(x[7] * 1606 - x[0] * 16305); x[7] = ta; x[0] = tb; }
    for (int i = 0; i < 8; ++i) out[i] = x[i];
}
#ifdef VP9ENC_NO_WPP_LF
static __attribute__((noinline, optimize("O2"))) void vp9v3_predict_nxn(
#else
static __attribute__((noinline, optimize("Os"))) void vp9v3_predict_nxn(
#endif
    unsigned n, unsigned mode, int have_above, int have_left,
    const uint8_t *top, const uint8_t *left, uint8_t tl, uint8_t *pred)
{
    if (mode == VP9_DC_PRED) {
        const unsigned sh = 31u - (unsigned)__builtin_clz(n);
        uint32_t dc;
        if (have_above && have_left) {
            uint32_t sum = n;
            for (unsigned i = 0; i < n; ++i) sum += top[i] + left[i];
            dc = sum >> (sh + 1u);
        } else if (have_above) {
            uint32_t sum = n >> 1;
            for (unsigned i = 0; i < n; ++i) sum += top[i];
            dc = sum >> sh;
        } else if (have_left) {
            uint32_t sum = n >> 1;
            for (unsigned i = 0; i < n; ++i) sum += left[i];
            dc = sum >> sh;
        } else {
            dc = 128u;
        }
        for (unsigned i = 0; i < n * n; ++i) pred[i] = (uint8_t)dc;
    } else if (mode == VP9_V_PRED) {
        for (unsigned r = 0; r < n; ++r)
            for (unsigned c = 0; c < n; ++c)
                pred[r * n + c] = have_above ? top[c] : 127u;
    } else if (mode == VP9_H_PRED) {
        for (unsigned r = 0; r < n; ++r) {
            uint8_t v = have_left ? left[r] : 129u;
            for (unsigned c = 0; c < n; ++c) pred[r * n + c] = v;
        }
    } else { /* VP9_TM_PRED */
        int tlv = have_above && have_left ? (int)tl : (!have_above ? 127 : 129);
        for (unsigned r = 0; r < n; ++r) {
            int lv = have_left ? (int)left[r] : 129;
            int base = lv - tlv;
            uint8_t *pr = pred + r * n;
            for (unsigned c = 0; c < n; ++c) {
                int av = have_above ? (int)top[c] : 127;
                pr[c] = vp9enc_clip8(base + av);
            }
        }
    }
}
#endif
