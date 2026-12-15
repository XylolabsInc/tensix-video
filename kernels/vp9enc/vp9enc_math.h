// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Freestanding VP9 Profile 0 intra prediction, 4x4 DCT/ADST, quantization, and mode selection. */
#ifndef VP9ENC_MATH_H
#define VP9ENC_MATH_H

#include <stdint.h>
#include "vp9enc_tables.h"

/* Exact reciprocal for SFPMUL24_HIGH(x, recip) >> 2 == x / q for all q in [8..1828], x in [0..16384]. */
static inline uint32_t vp9enc_quant_recip(uint32_t q)
{
    return ((1u << 25) + q - 1u) / q;
}

static inline int32_t vp9enc_round2(int32_t x, int n)
{
    return (x + (1 << (n - 1))) >> n;
}

static inline uint8_t vp9enc_clip8(int32_t x)
{
    return (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x);
}

/* 1D 4-point Forward DCT (exact transpose of VP9 v0.7 §8.7.1.3 idct4, gain sqrt(2)). */
static inline void vp9enc_fdct4_1d(const int32_t in[4], int32_t out[4])
{
    int32_t s0 = in[0] + in[3];
    int32_t s1 = in[1] + in[2];
    int32_t s2 = in[1] - in[2];
    int32_t s3 = in[0] - in[3];
    out[0] = vp9enc_round2((s0 + s1) * 11585, 14);
    out[2] = vp9enc_round2((s0 - s1) * 11585, 14);
    out[1] = vp9enc_round2(s3 * 15137 + s2 * 6270, 14);
    out[3] = vp9enc_round2(s3 * 6270 - s2 * 15137, 14);
}

/* 1D 4-point Forward ADST (exact transpose of VP9 v0.7 §8.7.1.6 iadst4, gain sqrt(2)). */
static inline void vp9enc_fadst4_1d(const int32_t in[4], int32_t out[4])
{
    int32_t x0 = in[0], x1 = in[1], x2 = in[2], x3 = in[3];
    out[0] = vp9enc_round2(5283 * x0 + 9929 * x1 + 13377 * x2 + 15212 * x3, 14);
    out[1] = vp9enc_round2(13377 * (x0 + x1 - x3), 14);
    out[2] = vp9enc_round2(15212 * x0 - 5283 * x1 - 13377 * x2 + 9929 * x3, 14);
    out[3] = vp9enc_round2(9929 * x0 - 15212 * x1 + 13377 * x2 - 5283 * x3, 14);
}

/* 1D 4-point Inverse DCT (VP9 v0.7 §8.7.1.3). */
static inline void vp9enc_idct4_1d(const int32_t in[4], int32_t out[4])
{
    int32_t s0 = vp9enc_round2((in[0] + in[2]) * 11585, 14);
    int32_t s1 = vp9enc_round2((in[0] - in[2]) * 11585, 14);
    int32_t s2 = vp9enc_round2(in[1] * 6270 - in[3] * 15137, 14);
    int32_t s3 = vp9enc_round2(in[1] * 15137 + in[3] * 6270, 14);
    out[0] = s0 + s3;
    out[1] = s1 + s2;
    out[2] = s1 - s2;
    out[3] = s0 - s3;
}

/* 1D 4-point Inverse ADST (VP9 v0.7 §8.7.1.6). */
static inline void vp9enc_iadst4_1d(const int32_t in[4], int32_t out[4])
{
    int32_t s0 = 5283 * in[0];
    int32_t s1 = 9929 * in[0];
    int32_t s2 = 13377 * in[1];
    int32_t s3 = 15212 * in[2];
    int32_t s4 = 5283 * in[2];
    int32_t s5 = 9929 * in[3];
    int32_t s6 = 15212 * in[3];
    int32_t s7 = in[0] - in[2] + in[3];
    int32_t x0 = s0 + s3 + s5;
    int32_t x1 = s1 - s4 - s6;
    int32_t x2 = 13377 * s7;
    int32_t x3 = s2;
    out[0] = vp9enc_round2(x0 + x3, 14);
    out[1] = vp9enc_round2(x1 + x3, 14);
    out[2] = vp9enc_round2(x2, 14);
    out[3] = vp9enc_round2(x0 + x1 - x3, 14);
}

/* Exact 4x4 forward + quant + dequant + inverse + reconstruct matching Tensix SFPU bit-for-bit.
 * tx_type: VP9_DCT_DCT (0), VP9_ADST_DCT (1: col=ADST, row=DCT), VP9_DCT_ADST (2: col=DCT, row=ADST).
 * base_q_idx must be in [1..255].
 */
static inline void vp9enc_tx_quant_recon_4x4(
    const uint8_t src[16], const uint8_t pred[16],
    unsigned tx_type, unsigned base_q_idx,
    uint8_t recon[16], int16_t levels[16])
{
    int32_t tmp[16], coef[16], dq[16], inv[16];
    int row_adst = (tx_type == VP9_DCT_ADST);
    int col_adst = (tx_type == VP9_ADST_DCT);

    /* Forward 1D row pass on (src - pred) * 16 */
    for (int r = 0; r < 4; ++r) {
        int32_t in[4], out[4];
        for (int c = 0; c < 4; ++c) {
            in[c] = ((int32_t)src[r * 4 + c] - (int32_t)pred[r * 4 + c]) << 4;
        }
        if (row_adst) vp9enc_fadst4_1d(in, out);
        else vp9enc_fdct4_1d(in, out);
        for (int c = 0; c < 4; ++c) tmp[r * 4 + c] = out[c];
    }

    /* Forward 1D col pass + round2(..., 2) */
    for (int c = 0; c < 4; ++c) {
        int32_t in[4], out[4];
        for (int r = 0; r < 4; ++r) in[r] = tmp[r * 4 + c];
        if (col_adst) vp9enc_fadst4_1d(in, out);
        else vp9enc_fdct4_1d(in, out);
        for (int r = 0; r < 4; ++r) coef[r * 4 + c] = vp9enc_round2(out[r], 2);
    }

    /* Quantize using exact SFPMUL24 reciprocal + dequantize */
    uint32_t dc_q = vp9enc_dc_step[base_q_idx];
    uint32_t ac_q = vp9enc_ac_step[base_q_idx];
    uint32_t dc_bias = dc_q >> 1;
    uint32_t ac_bias = ac_q >> 1;
    uint32_t dc_recip = vp9enc_quant_recip(dc_q);
    uint32_t ac_recip = vp9enc_quant_recip(ac_q);

    for (int i = 0; i < 16; ++i) {
        int32_t c = coef[i];
        uint32_t q = (i == 0) ? dc_q : ac_q;
        uint32_t bias = (i == 0) ? dc_bias : ac_bias;
        uint32_t recip = (i == 0) ? dc_recip : ac_recip;
        uint32_t abs_c = (uint32_t)(c < 0 ? -c : c);
        uint32_t x = abs_c + bias;
        uint32_t mag = (uint32_t)(((uint64_t)x * (uint64_t)recip) >> 25);
        int32_t lvl = (c < 0) ? -(int32_t)mag : (int32_t)mag;
        levels[i] = (int16_t)lvl;
        dq[i] = lvl * (int32_t)q;
    }

    /* Inverse 1D row pass (VP9 §8.7.2: row first, then col) */
    for (int r = 0; r < 4; ++r) {
        int32_t in[4], out[4];
        for (int c = 0; c < 4; ++c) in[c] = dq[r * 4 + c];
        if (row_adst) vp9enc_iadst4_1d(in, out);
        else vp9enc_idct4_1d(in, out);
        for (int c = 0; c < 4; ++c) tmp[r * 4 + c] = out[c];
    }

    /* Inverse 1D col pass + round2(..., 4) + pred + clip8 */
    for (int c = 0; c < 4; ++c) {
        int32_t in[4], out[4];
        for (int r = 0; r < 4; ++r) in[r] = tmp[r * 4 + c];
        if (col_adst) vp9enc_iadst4_1d(in, out);
        else vp9enc_idct4_1d(in, out);
        for (int r = 0; r < 4; ++r) {
            inv[r * 4 + c] = vp9enc_round2(out[r], 4);
        }
    }

    for (int i = 0; i < 16; ++i) {
        recon[i] = vp9enc_clip8((int32_t)pred[i] + inv[i]);
    }
}

/* 4x4 intra prediction (VP9 v0.7 §8.5.1) for DC (0), V (1), H (2). */
static inline void vp9enc_predict_4x4(
    unsigned mode, int have_above, int have_left,
    const uint8_t top[4], const uint8_t left[4], uint8_t pred[16])
{
    if (mode == VP9_DC_PRED) {
        uint32_t dc;
        if (have_above && have_left) {
            uint32_t sum = 4u;
            for (int i = 0; i < 4; ++i) sum += top[i] + left[i];
            dc = sum >> 3;
        } else if (have_above) {
            uint32_t sum = 2u;
            for (int i = 0; i < 4; ++i) sum += top[i];
            dc = sum >> 2;
        } else if (have_left) {
            uint32_t sum = 2u;
            for (int i = 0; i < 4; ++i) sum += left[i];
            dc = sum >> 2;
        } else {
            dc = 128u;
        }
        for (int i = 0; i < 16; ++i) pred[i] = (uint8_t)dc;
    } else if (mode == VP9_V_PRED) {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                pred[r * 4 + c] = have_above ? top[c] : 127u;
            }
        }
    } else { /* VP9_H_PRED */
        for (int r = 0; r < 4; ++r) {
            uint8_t v = have_left ? left[r] : 129u;
            for (int c = 0; c < 4; ++c) {
                pred[r * 4 + c] = v;
            }
        }
    }
}

/* Integer token-bit cost estimate for one 4x4 block. */
static inline uint32_t vp9enc_est_bits_4x4(const int16_t levels[16])
{
    uint32_t bits = 1u; /* EOB */
    for (int i = 0; i < 16; ++i) {
        int32_t v = levels[i];
        uint32_t m = (uint32_t)(v < 0 ? -v : v);
        if (m) {
            bits += 3u;
            if (m > 1u) {
                bits += 2u;
                uint32_t t = m;
                while (t >= 4u) {
                    bits += 1u;
                    t >>= 1;
                }
            }
        }
    }
    return bits;
}

static inline uint32_t vp9enc_lambda(unsigned base_q_idx)
{
    uint32_t q = vp9enc_ac_step[base_q_idx];
    return (q * q) >> 6;
}

#endif /* VP9ENC_MATH_H */
