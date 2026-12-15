// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_INTER_WARP_H
#define AV1_INTER_WARP_H

#include "bits.h"
#include <stdint.h>

static inline int32_t av1_round2_i32(int32_t x, unsigned n) {
    if (!n) return x;
    return (x + (1 << (n - 1))) >> n;
}

static inline int64_t av1_round2_i64(int64_t x, unsigned n) {
    if (!n) return x;
    return (x + (INT64_C(1) << (n - 1))) >> n;
}

static inline int32_t av1_round2_signed_i64(int64_t x, unsigned n) {
    if (!n) return (int32_t)x;
    if (x >= 0) return (int32_t)((x + (INT64_C(1) << (n - 1))) >> n);
    return -(int32_t)(((-x) + (INT64_C(1) << (n - 1))) >> n);
}

static inline int64_t av1_clip_i64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

static inline unsigned av1_floor_log2_u64(uint64_t x) {
    unsigned n = 0;
    while (x > 1) {
        x >>= 1;
        ++n;
    }
    return n;
}

/* AV1 Section 7.11.3.7 Div_Lut[257] */
static const int16_t av1_warp_div_lut[257] = {
    16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948, 15888, 15828, 15768, 15709, 15650, 15592, 15534, 15477,
    15420, 15364, 15308, 15252, 15197, 15142, 15087, 15033, 14980, 14926, 14873, 14821, 14769, 14717, 14665, 14614,
    14564, 14513, 14463, 14413, 14364, 14315, 14266, 14218, 14170, 14122, 14075, 14028, 13981, 13935, 13888, 13843,
    13797, 13752, 13707, 13662, 13618, 13574, 13530, 13487, 13443, 13400, 13358, 13315, 13273, 13231, 13190, 13148,
    13107, 13066, 13026, 12985, 12945, 12906, 12866, 12827, 12788, 12749, 12710, 12672, 12633, 12596, 12558, 12520,
    12483, 12446, 12409, 12373, 12336, 12300, 12264, 12228, 12193, 12157, 12122, 12087, 12053, 12018, 11984, 11950,
    11916, 11882, 11848, 11815, 11782, 11749, 11716, 11683, 11651, 11619, 11586, 11555, 11523, 11491, 11460, 11429,
    11398, 11367, 11336, 11305, 11275, 11245, 11215, 11185, 11155, 11125, 11096, 11067, 11038, 11009, 10980, 10951,
    10923, 10894, 10866, 10838, 10810, 10782, 10755, 10727, 10700, 10673, 10645, 10618, 10592, 10565, 10538, 10512,
    10486, 10460, 10434, 10408, 10382, 10356, 10331, 10305, 10280, 10255, 10230, 10205, 10180, 10156, 10131, 10107,
    10082, 10058, 10034, 10010,  9986,  9963,  9939,  9916,  9892,  9869,  9846,  9823,  9800,  9777,  9754,  9732,
     9709,  9687,  9664,  9642,  9620,  9598,  9576,  9554,  9533,  9511,  9489,  9468,  9447,  9425,  9404,  9383,
     9362,  9341,  9321,  9300,  9279,  9259,  9239,  9218,  9198,  9178,  9158,  9138,  9118,  9098,  9079,  9059,
     9039,  9020,  9001,  8981,  8962,  8943,  8924,  8905,  8886,  8867,  8849,  8830,  8812,  8793,  8775,  8756,
     8738,  8720,  8702,  8684,  8666,  8648,  8630,  8613,  8595,  8577,  8560,  8542,  8525,  8508,  8490,  8473,
     8456,  8439,  8422,  8405,  8389,  8372,  8355,  8339,  8322,  8306,  8289,  8273,  8257,  8240,  8224,  8208,
     8192
};

static inline void av1_resolve_divisor(int64_t d, int *div_shift, int32_t *div_factor) {
    uint64_t ad = (uint64_t)(d < 0 ? -d : d);
    unsigned n = av1_floor_log2_u64(ad);
    uint64_t e = ad - (UINT64_C(1) << n);
    uint64_t f = n > 8 ? (e + (UINT64_C(1) << (n - 9))) >> (n - 8) : e << (8 - n);
    *div_shift = (int)(n + 14);
    *div_factor = d < 0 ? -(int32_t)av1_warp_div_lut[f] : (int32_t)av1_warp_div_lut[f];
}

/* AV1 Section 7.11.3.6 Setup shear process */
static inline unsigned av1_setup_shear(const int32_t warp_params[6],
                                       int32_t *alpha, int32_t *beta,
                                       int32_t *gamma, int32_t *delta) {
    int32_t alpha_init = (int32_t)av1_clip_i64((int64_t)warp_params[2] - 65536, -32768, 32767);
    int32_t beta_init = (int32_t)av1_clip_i64((int64_t)warp_params[3], -32768, 32767);
    if (!warp_params[2]) return 0;
    int div_shift = 0;
    int32_t div_factor = 0;
    av1_resolve_divisor((int64_t)warp_params[2], &div_shift, &div_factor);
    int64_t v = (int64_t)warp_params[4] * INT64_C(65536);
    int32_t gamma_init = (int32_t)av1_clip_i64(av1_round2_signed_i64(v * div_factor, (unsigned)div_shift), -32768, 32767);
    int64_t w = (int64_t)warp_params[3] * (int64_t)warp_params[4];
    int32_t delta_init = (int32_t)av1_clip_i64((int64_t)warp_params[5] - av1_round2_signed_i64(w * div_factor, (unsigned)div_shift) - 65536, -32768, 32767);
    int32_t a = av1_round2_signed_i64(alpha_init, 6) * 64;
    int32_t b = av1_round2_signed_i64(beta_init, 6) * 64;
    int32_t g = av1_round2_signed_i64(gamma_init, 6) * 64;
    int32_t d = av1_round2_signed_i64(delta_init, 6) * 64;
    if (alpha) *alpha = a;
    if (beta) *beta = b;
    if (gamma) *gamma = g;
    if (delta) *delta = d;
    int32_t aa = a < 0 ? -a : a, ab = b < 0 ? -b : b;
    int32_t ag = g < 0 ? -g : g, ad = d < 0 ? -d : d;
    if (4 * aa + 7 * ab >= 65536) return 0;
    if (4 * ag + 4 * ad >= 65536) return 0;
    return 1;
}

static inline int64_t av1_ls_product(int64_t a, int64_t b) {
    return ((a * b) >> 2) + (a + b);
}

/* AV1 Section 7.11.3.8 Warp estimation process */
static inline unsigned av1_estimate_warp(unsigned row, unsigned col, unsigned bw, unsigned bh,
                                         int16_t mvy, int16_t mvx,
                                         const int32_t cand[8][4], unsigned num_samples,
                                         int32_t out[6]) {
    int64_t a00 = 0, a01 = 0, a11 = 0, bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    int32_t mid_y = (int32_t)(row * 4 + bh * 2 - 1);
    int32_t mid_x = (int32_t)(col * 4 + bw * 2 - 1);
    int32_t suy = mid_y * 8, sux = mid_x * 8;
    int32_t duy = suy + (int32_t)mvy, dux = sux + (int32_t)mvx;
    for (unsigned i = 0; i < num_samples; ++i) {
        int32_t sy = cand[i][0] - suy;
        int32_t sx = cand[i][1] - sux;
        int32_t dy = cand[i][2] - duy;
        int32_t dx = cand[i][3] - dux;
        int32_t adx = sx - dx; if (adx < 0) adx = -adx;
        int32_t ady = sy - dy; if (ady < 0) ady = -ady;
        if (adx < 256 && ady < 256) {
            a00 += av1_ls_product(sx, sx) + 8;
            a01 += av1_ls_product(sx, sy) + 4;
            a11 += av1_ls_product(sy, sy) + 8;
            bx0 += av1_ls_product(sx, dx) + 8;
            bx1 += av1_ls_product(sy, dx) + 4;
            by0 += av1_ls_product(sx, dy) + 4;
            by1 += av1_ls_product(sy, dy) + 8;
        }
    }
    int64_t det = a00 * a11 - a01 * a01;
    if (!det) return 0;
    int div_shift = 0;
    int32_t div_factor = 0;
    av1_resolve_divisor(det, &div_shift, &div_factor);
    div_shift -= 16;
    if (div_shift < 0) {
        div_factor <<= (-div_shift);
        div_shift = 0;
    }
    const int64_t clamp_nd = 8192;
    const int64_t clamp_tr = INT64_C(1) << 23;
    int64_t p2 = av1_round2_signed_i64((a11 * bx0 - a01 * bx1) * (int64_t)div_factor, (unsigned)div_shift);
    int64_t p3 = av1_round2_signed_i64((-a01 * bx0 + a00 * bx1) * (int64_t)div_factor, (unsigned)div_shift);
    int64_t p4 = av1_round2_signed_i64((a11 * by0 - a01 * by1) * (int64_t)div_factor, (unsigned)div_shift);
    int64_t p5 = av1_round2_signed_i64((-a01 * by0 + a00 * by1) * (int64_t)div_factor, (unsigned)div_shift);
    out[2] = (int32_t)av1_clip_i64(p2, 65536 - clamp_nd + 1, 65536 + clamp_nd - 1);
    out[3] = (int32_t)av1_clip_i64(p3, -clamp_nd + 1, clamp_nd - 1);
    out[4] = (int32_t)av1_clip_i64(p4, -clamp_nd + 1, clamp_nd - 1);
    out[5] = (int32_t)av1_clip_i64(p5, 65536 - clamp_nd + 1, 65536 + clamp_nd - 1);
    int64_t vx = (int64_t)mvx * 8192 - ((int64_t)mid_x * (out[2] - 65536) + (int64_t)mid_y * out[3]);
    int64_t vy = (int64_t)mvy * 8192 - ((int64_t)mid_x * out[4] + (int64_t)mid_y * (out[5] - 65536));
    out[0] = (int32_t)av1_clip_i64(vx, -clamp_tr, clamp_tr - 1);
    out[1] = (int32_t)av1_clip_i64(vy, -clamp_tr, clamp_tr - 1);
    return av1_setup_shear(out, NULL, NULL, NULL, NULL);
}

#endif
