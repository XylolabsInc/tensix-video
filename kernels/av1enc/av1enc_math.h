// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1ENC_MATH_H
#define AV1ENC_MATH_H
#include <stdint.h>
#include "av1enc_tables.h"

/* AV1 Spec v1.0.0 8x8 intra pred, 16x16 luma / odd-luma 8-tap regular chroma MC,
 * 8x8 DCT/IDCT, and SFPMUL24-matched quant/dequant + integer RDO helpers. */

enum { AV1ENC_DC = 0, AV1ENC_V = 1, AV1ENC_H = 2 };
enum { AV1ENC_INTER_GLOBAL = 0, AV1ENC_INTER_NEAREST = 1, AV1ENC_INTER_NEW = 2, AV1ENC_INTER_NEAR = 3 };

static inline int32_t av1enc_clip16(int32_t v) {
    return v < -32768 ? -32768 : v > 32767 ? 32767 : v;
}

static inline uint8_t av1enc_clip8(int32_t v) {
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

static inline int32_t av1enc_round12(int32_t v) {
    return (v + 2048) >> 12;
}

static inline uint32_t av1enc_recip24(uint32_t q) {
    return ((1u << 24) + q - 1u) / q;
}

static inline uint32_t av1enc_quant_bias(uint32_t q) {
    return q / 3u;
}

/* Exact SFPMUL24-matched quantization: ((|c| + bias) * recip24) >> 24. */
static inline int32_t av1enc_quant_scalar(int32_t c, uint32_t bias, uint32_t recip24) {
    uint32_t mag = (uint32_t)(c < 0 ? -c : c);
    uint32_t q = (uint32_t)(((uint64_t)(mag + bias) * (uint64_t)recip24) >> 24);
    return c < 0 ? -(int32_t)q : (int32_t)q;
}

static inline int32_t av1enc_dequant_scalar(int32_t level, uint32_t step) {
    uint32_t mag = (uint32_t)(level < 0 ? -level : level);
    int32_t val = (int32_t)((mag * step) & 0xffffffu);
    return av1enc_clip16(level < 0 ? -val : val);
}

static inline uint32_t av1enc_lambda(uint32_t ac_q) {
    /* Integer RD Lagrange multiplier calibrated for 8-bit SSE + estimated bits. */
    uint32_t l = (ac_q * ac_q) >> 10;
    return l > 0u ? l : 1u;
}

/* AV1 Section 7.11.2 8x8 DC / V / H prediction with AV1 edge availability defaults. */
static inline void av1enc_predict_8x8(uint8_t dst[64], const uint8_t above_in[8],
                                      const uint8_t left_in[8], int has_above, int has_left,
                                      unsigned mode) {
    uint8_t above[8], left[8];
    uint8_t top0 = has_above ? above_in[0] : 127u;
    uint8_t side0 = has_left ? left_in[0] : 129u;
    for (int i = 0; i < 8; ++i) {
        above[i] = has_above ? above_in[i] : has_left ? side0 : 127u;
        left[i] = has_left ? left_in[i] : has_above ? top0 : 129u;
    }
    if (mode == AV1ENC_V) {
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) dst[r * 8 + c] = above[c];
    } else if (mode == AV1ENC_H) {
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) dst[r * 8 + c] = left[r];
    } else {
        uint8_t dc = 128u;
        if (has_above && has_left) {
            unsigned s = 0;
            for (int i = 0; i < 8; ++i) s += above[i] + left[i];
            dc = (uint8_t)((s + 8u) >> 4);
        } else if (has_above) {
            unsigned s = 0;
            for (int i = 0; i < 8; ++i) s += above[i];
            dc = (uint8_t)((s + 4u) >> 3);
        } else if (has_left) {
            unsigned s = 0;
            for (int i = 0; i < 8; ++i) s += left[i];
            dc = (uint8_t)((s + 4u) >> 3);
        }
        for (int i = 0; i < 64; ++i) dst[i] = dc;
    }
}

static inline uint32_t av1enc_est_mv_comp_bits_hp(int32_t diff_q3, int allow_hp) {
    if (diff_q3 == 0) return 0u;
    uint32_t mag = (uint32_t)(diff_q3 < 0 ? -diff_q3 : diff_q3);
    uint32_t m = (mag - 1u) >> 3;
    uint32_t hp_b = allow_hp ? 1u : 0u;
    if (m < 2u) return 5u + hp_b;
    return 6u + hp_b + 2u * av1enc_log2(m);
}

static inline uint32_t av1enc_est_mv_diff_bits(int32_t dy_q3, int32_t dx_q3, int allow_hp) {
    return 2u + av1enc_est_mv_comp_bits_hp(dy_q3, allow_hp)
              + av1enc_est_mv_comp_bits_hp(dx_q3, allow_hp);
}

static inline int32_t av1enc_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

#ifndef AV1ENC_NO_MC_ME

/* AV1 Section 7.11.3.4 8-tap regular 16-phase subpel MC from clamped 104x104 luma L1 window
 * (origin at offset +19, +19 relative to SB origin). MV is in 1/8-pel units (range [-128..128]).
 * Exact AV1 8-bit single-prediction rounding: InterRound0=3 (int16 intermediate), InterRound1=11. */

static __attribute__((noinline, unused)) void av1enc_mc_luma_16x16_win(
    const uint8_t ref_y[104 * 104], unsigned lx0, unsigned ly0,
    int32_t mv_y_q3, int32_t mv_x_q3, uint8_t dst[256])
{
    int ir = mv_y_q3 >> 3, ic = mv_x_q3 >> 3;
    int pr = (mv_y_q3 & 7) << 1, pc = (mv_x_q3 & 7) << 1;
    const uint8_t *base = &ref_y[(unsigned)((int)ly0 + 19 + ir) * 104u + (unsigned)((int)lx0 + 19 + ic)];

    if (pr == 0 && pc == 0) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t *rp = base + r * 104;
            uint8_t *dp = dst + r * 16;
            for (int c = 0; c < 16; ++c) dp[c] = rp[c];
        }
        return;
    }
    if (pr == 0) {
        const int16_t *th = av1enc_subpel_taps[pc];
        const int t1 = th[1], t2 = th[2], t3 = th[3], t4 = th[4], t5 = th[5], t6 = th[6];
        for (int r = 0; r < 16; ++r) {
            const uint8_t *rp = base + r * 104;
            uint8_t *dp = dst + r * 16;
            int a0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
            for (int c = 0; c < 16; ++c) {
                int a5 = rp[c + 3];
                int s = t1 * a0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                int h = (s + 4) >> 3;
                dp[c] = av1enc_clip8((h + 8) >> 4);
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
        return;
    }
    if (pc == 0) {
        const int16_t *tv = av1enc_subpel_taps[pr];
        const int t1 = tv[1], t2 = tv[2], t3 = tv[3], t4 = tv[4], t5 = tv[5], t6 = tv[6];
        for (int c = 0; c < 16; ++c) {
            const uint8_t *rp = base + c;
            uint8_t *dp = dst + c;
            int a0 = rp[-208], a1 = rp[-104], a2 = rp[0], a3 = rp[104], a4 = rp[208];
            const uint8_t *np = rp + 312;
            for (int r = 0; r < 16; ++r) {
                int a5 = *np; np += 104;
                int s = t1 * a0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                *dp = av1enc_clip8((s + 64) >> 7);
                dp += 16;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
        return;
    }

    int16_t tmp[21][16];
    const int16_t *th = av1enc_subpel_taps[pc];
    const int h1 = th[1], h2 = th[2], h3 = th[3], h4 = th[4], h5 = th[5], h6 = th[6];
    for (int r = 0; r < 21; ++r) {
        const uint8_t *rp = base + (r - 2) * 104;
        int16_t *dp = tmp[r];
        int a0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
        for (int c = 0; c < 16; ++c) {
            int a5 = rp[c + 3];
            int s = h1 * a0 + h2 * a1 + h3 * a2 + h4 * a3 + h5 * a4 + h6 * a5;
            dp[c] = (int16_t)((s + 4) >> 3); /* InterRound0 = 3 */
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
    const int16_t *tv = av1enc_subpel_taps[pr];
    const int v1 = tv[1], v2 = tv[2], v3 = tv[3], v4 = tv[4], v5 = tv[5], v6 = tv[6];
    for (int c = 0; c < 16; ++c) {
        uint8_t *dp = dst + c;
        int a0 = tmp[0][c], a1 = tmp[1][c], a2 = tmp[2][c], a3 = tmp[3][c], a4 = tmp[4][c];
        for (int r = 0; r < 16; ++r) {
            int a5 = tmp[r + 5][c];
            int s = v1 * a0 + v2 * a1 + v3 * a2 + v4 * a3 + v5 * a4 + v6 * a5;
            *dp = av1enc_clip8((s + 1024) >> 11); /* InterRound1 = 11 */
            dp += 16;
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
}

/* AV1 Section 7.11.3.4 8-tap regular 16-phase chroma MC from clamped 56x56 L1 window
 * (origin at offset +11, +11 relative to SB chroma origin). MV is in 1/8-luma = 1/16-chroma units. */
static __attribute__((noinline, unused)) void av1enc_mc_chroma_8x8_win(
    const uint8_t ref_c[56 * 56], unsigned cx0, unsigned cy0,
    int32_t mv_y_q3, int32_t mv_x_q3, uint8_t dst[64])
{
    int ir = mv_y_q3 >> 4, ic = mv_x_q3 >> 4;
    int pr = mv_y_q3 & 15, pc = mv_x_q3 & 15;
    const uint8_t *base = &ref_c[(unsigned)((int)cy0 + 11 + ir) * 56u + (unsigned)((int)cx0 + 11 + ic)];

    if (pr == 0 && pc == 0) {
        for (int r = 0; r < 8; ++r) {
            const uint8_t *rp = base + r * 56;
            uint8_t *dp = dst + r * 8;
            for (int c = 0; c < 8; ++c) dp[c] = rp[c];
        }
        return;
    }
    if (pr == 0) {
        const int16_t *th = av1enc_subpel_taps[pc];
        const int t1 = th[1], t2 = th[2], t3 = th[3], t4 = th[4], t5 = th[5], t6 = th[6];
        for (int r = 0; r < 8; ++r) {
            const uint8_t *rp = base + r * 56;
            uint8_t *dp = dst + r * 8;
            int a0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
            for (int c = 0; c < 8; ++c) {
                int a5 = rp[c + 3];
                int s = t1 * a0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                int h = (s + 4) >> 3;
                dp[c] = av1enc_clip8((h + 8) >> 4);
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
        return;
    }
    if (pc == 0) {
        const int16_t *tv = av1enc_subpel_taps[pr];
        const int t1 = tv[1], t2 = tv[2], t3 = tv[3], t4 = tv[4], t5 = tv[5], t6 = tv[6];
        for (int c = 0; c < 8; ++c) {
            const uint8_t *rp = base + c;
            uint8_t *dp = dst + c;
            int a0 = rp[-112], a1 = rp[-56], a2 = rp[0], a3 = rp[56], a4 = rp[112];
            const uint8_t *np = rp + 168;
            for (int r = 0; r < 8; ++r) {
                int a5 = *np; np += 56;
                int s = t1 * a0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                *dp = av1enc_clip8((s + 64) >> 7);
                dp += 8;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
        return;
    }

    int16_t tmp[13][8];
    const int16_t *th = av1enc_subpel_taps[pc];
    const int h1 = th[1], h2 = th[2], h3 = th[3], h4 = th[4], h5 = th[5], h6 = th[6];
    for (int r = 0; r < 13; ++r) {
        const uint8_t *rp = base + (r - 2) * 56;
        int16_t *dp = tmp[r];
        int a0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
        for (int c = 0; c < 8; ++c) {
            int a5 = rp[c + 3];
            int s = h1 * a0 + h2 * a1 + h3 * a2 + h4 * a3 + h5 * a4 + h6 * a5;
            dp[c] = (int16_t)((s + 4) >> 3); /* InterRound0 = 3 */
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
    const int16_t *tv = av1enc_subpel_taps[pr];
    const int v1 = tv[1], v2 = tv[2], v3 = tv[3], v4 = tv[4], v5 = tv[5], v6 = tv[6];
    for (int c = 0; c < 8; ++c) {
        uint8_t *dp = dst + c;
        int a0 = tmp[0][c], a1 = tmp[1][c], a2 = tmp[2][c], a3 = tmp[3][c], a4 = tmp[4][c];
        for (int r = 0; r < 8; ++r) {
            int a5 = tmp[r + 5][c];
            int s = v1 * a0 + v2 * a1 + v3 * a2 + v4 * a3 + v5 * a4 + v6 * a5;
            *dp = av1enc_clip8((s + 1024) >> 11); /* InterRound1 = 11 */
            dp += 8;
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
}

static inline uint32_t av1enc_u8_adiff(uint32_t a, uint32_t b) {
    int32_t d = (int32_t)a - (int32_t)b;
    int32_t m = d >> 31;
    return (uint32_t)((d ^ m) - m);
}

static __attribute__((noinline, unused)) uint32_t av1enc_sad_int_16x16_win(
    const uint8_t src_y16[256], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, int dy, int dx, uint32_t max_sad, unsigned rstep)
{
    uint32_t sad = 0u;
    const uint8_t *sp = src_y16;
    const uint8_t *rp = &ref_y[(unsigned)((int)ly0 + 19 + dy) * 104u + (unsigned)((int)lx0 + 19 + dx)];
    const unsigned s_inc = 16u * rstep;
    const unsigned r_inc = 104u * rstep;
    const uint32_t lim = (rstep == 2u) ? (max_sad >> 1) : max_sad;
    for (unsigned r = 0u; r < 16u; r += rstep) {
        for (unsigned c = 0u; c < 16u; c += 4u) {
            sad += av1enc_u8_adiff(sp[c + 0u], rp[c + 0u])
                 + av1enc_u8_adiff(sp[c + 1u], rp[c + 1u])
                 + av1enc_u8_adiff(sp[c + 2u], rp[c + 2u])
                 + av1enc_u8_adiff(sp[c + 3u], rp[c + 3u]);
        }
        if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
        sp += s_inc; rp += r_inc;
    }
    return (rstep == 2u) ? (sad << 1) : sad;
}

static __attribute__((noinline, unused)) uint32_t av1enc_sad_bilin_16x16_win(
    const uint8_t src_y16[256], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, int tr, int tc, uint32_t max_sad)
{
    int ir = tr >> 3, ic = tc >> 3;
    int fr = tr & 7, fc = tc & 7;
    if (fr == 0 && fc == 0) {
        return av1enc_sad_int_16x16_win(src_y16, ref_y, lx0, ly0, ir, ic, max_sad, 2u);
    }
    const uint8_t *rp = &ref_y[(unsigned)((int)ly0 + 19 + ir) * 104u + (unsigned)((int)lx0 + 19 + ic)];
    const uint8_t *sp = src_y16;
    const uint32_t lim = max_sad >> 1;
    uint32_t sad = 0u;

    if (fr == 0 && fc == 4) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            for (unsigned c = 0u; c < 16u; c += 4u) {
                uint32_t r0 = rp[c], r1 = rp[c + 1u], r2 = rp[c + 2u], r3 = rp[c + 3u], r4 = rp[c + 4u];
                sad += av1enc_u8_adiff(sp[c + 0u], (r0 + r1 + 1u) >> 1)
                     + av1enc_u8_adiff(sp[c + 1u], (r1 + r2 + 1u) >> 1)
                     + av1enc_u8_adiff(sp[c + 2u], (r2 + r3 + 1u) >> 1)
                     + av1enc_u8_adiff(sp[c + 3u], (r3 + r4 + 1u) >> 1);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    if (fr == 4 && fc == 0) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            const uint8_t *rn = rp + 104u;
            for (unsigned c = 0u; c < 16u; c += 4u) {
                sad += av1enc_u8_adiff(sp[c + 0u], ((uint32_t)rp[c + 0u] + rn[c + 0u] + 1u) >> 1)
                     + av1enc_u8_adiff(sp[c + 1u], ((uint32_t)rp[c + 1u] + rn[c + 1u] + 1u) >> 1)
                     + av1enc_u8_adiff(sp[c + 2u], ((uint32_t)rp[c + 2u] + rn[c + 2u] + 1u) >> 1)
                     + av1enc_u8_adiff(sp[c + 3u], ((uint32_t)rp[c + 3u] + rn[c + 3u] + 1u) >> 1);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    if (fr == 4 && fc == 4) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            const uint8_t *rn = rp + 104u;
            for (unsigned c = 0u; c < 16u; c += 4u) {
                uint32_t a0 = rp[c], a1 = rp[c + 1u], a2 = rp[c + 2u], a3 = rp[c + 3u], a4 = rp[c + 4u];
                uint32_t b0 = rn[c], b1 = rn[c + 1u], b2 = rn[c + 2u], b3 = rn[c + 3u], b4 = rn[c + 4u];
                sad += av1enc_u8_adiff(sp[c + 0u], (a0 + a1 + b0 + b1 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 1u], (a1 + a2 + b1 + b2 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 2u], (a2 + a3 + b2 + b3 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 3u], (a3 + a4 + b3 + b4 + 2u) >> 2);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    if (fr == 0 && fc == 2) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            for (unsigned c = 0u; c < 16u; c += 4u) {
                uint32_t r0 = rp[c], r1 = rp[c + 1u], r2 = rp[c + 2u], r3 = rp[c + 3u], r4 = rp[c + 4u];
                sad += av1enc_u8_adiff(sp[c + 0u], ((r0 << 1) + r0 + r1 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 1u], ((r1 << 1) + r1 + r2 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 2u], ((r2 << 1) + r2 + r3 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 3u], ((r3 << 1) + r3 + r4 + 2u) >> 2);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    if (fr == 0 && fc == 6) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            for (unsigned c = 0u; c < 16u; c += 4u) {
                uint32_t r0 = rp[c], r1 = rp[c + 1u], r2 = rp[c + 2u], r3 = rp[c + 3u], r4 = rp[c + 4u];
                sad += av1enc_u8_adiff(sp[c + 0u], (r0 + (r1 << 1) + r1 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 1u], (r1 + (r2 << 1) + r2 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 2u], (r2 + (r3 << 1) + r3 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 3u], (r3 + (r4 << 1) + r4 + 2u) >> 2);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    if (fc == 0 && fr == 2) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            const uint8_t *rn = rp + 104u;
            for (unsigned c = 0u; c < 16u; c += 4u) {
                uint32_t a0 = rp[c], a1 = rp[c + 1u], a2 = rp[c + 2u], a3 = rp[c + 3u];
                sad += av1enc_u8_adiff(sp[c + 0u], ((a0 << 1) + a0 + rn[c + 0u] + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 1u], ((a1 << 1) + a1 + rn[c + 1u] + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 2u], ((a2 << 1) + a2 + rn[c + 2u] + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 3u], ((a3 << 1) + a3 + rn[c + 3u] + 2u) >> 2);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    if (fc == 0 && fr == 6) {
        for (unsigned r = 0u; r < 16u; r += 2u) {
            const uint8_t *rn = rp + 104u;
            for (unsigned c = 0u; c < 16u; c += 4u) {
                uint32_t b0 = rn[c], b1 = rn[c + 1u], b2 = rn[c + 2u], b3 = rn[c + 3u];
                sad += av1enc_u8_adiff(sp[c + 0u], ((uint32_t)rp[c + 0u] + (b0 << 1) + b0 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 1u], ((uint32_t)rp[c + 1u] + (b1 << 1) + b1 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 2u], ((uint32_t)rp[c + 2u] + (b2 << 1) + b2 + 2u) >> 2)
                     + av1enc_u8_adiff(sp[c + 3u], ((uint32_t)rp[c + 3u] + (b3 << 1) + b3 + 2u) >> 2);
            }
            if (sad > lim) return sad << 1;
            sp += 32u; rp += 208u;
        }
        return sad << 1;
    }
    uint32_t wy0 = (uint32_t)(8 - fr), wy1 = (uint32_t)fr;
    uint32_t wx0 = (uint32_t)(8 - fc), wx1 = (uint32_t)fc;
    uint32_t w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    for (unsigned r = 0u; r < 16u; r += 2u) {
        const uint8_t *rn = rp + 104u;
        for (unsigned c = 0u; c < 16u; c += 4u) {
            uint32_t a0 = rp[c], a1 = rp[c + 1u], a2 = rp[c + 2u], a3 = rp[c + 3u], a4 = rp[c + 4u];
            uint32_t b0 = rn[c], b1 = rn[c + 1u], b2 = rn[c + 2u], b3 = rn[c + 3u], b4 = rn[c + 4u];
            sad += av1enc_u8_adiff(sp[c + 0u], (w00 * a0 + w01 * a1 + w10 * b0 + w11 * b1 + 32u) >> 6)
                 + av1enc_u8_adiff(sp[c + 1u], (w00 * a1 + w01 * a2 + w10 * b1 + w11 * b2 + 32u) >> 6)
                 + av1enc_u8_adiff(sp[c + 2u], (w00 * a2 + w01 * a3 + w10 * b2 + w11 * b3 + 32u) >> 6)
                 + av1enc_u8_adiff(sp[c + 3u], (w00 * a3 + w01 * a4 + w10 * b3 + w11 * b4 + 32u) >> 6);
        }
        if (sad > lim) return sad << 1;
        sp += 32u; rp += 208u;
    }
    return sad << 1;
}

static inline void av1enc_search_mv_win(
    const uint8_t src_y16[256], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, int32_t pred_y_q3, int32_t pred_x_q3,
    uint32_t ac_q, int allow_hp, int enable_subpel,
    int32_t *out_y_q3, int32_t *out_x_q3)
{
    uint32_t mv_weight = (ac_q >> 3) + 1u;
    int32_t cand_r[2] = { 0, av1enc_clamp_i32((pred_y_q3 + (pred_y_q3 >= 0 ? 4 : -4)) / 8, -16, 16) };
    int32_t cand_c[2] = { 0, av1enc_clamp_i32((pred_x_q3 + (pred_x_q3 >= 0 ? 4 : -4)) / 8, -16, 16) };

    uint64_t visited[33];
    for (int i = 0; i < 33; ++i) visited[i] = 0ULL;

    int best_r = 0, best_c = 0;
    uint32_t best_cost = ~0u;
    int best_len = 0x7fffffff;

    for (int s = 0; s < 2; ++s) {
        int r = cand_r[s], c = cand_c[s];
        uint64_t bit = 1ULL << (unsigned)(c + 16);
        if (visited[r + 16] & bit) continue;
        visited[r + 16] |= bit;
        uint32_t pen = mv_weight * av1enc_est_mv_diff_bits(r * 8 - pred_y_q3, c * 8 - pred_x_q3, allow_hp);
        uint32_t lim = (best_cost > pen) ? (best_cost - pen) : 0u;
        uint32_t cost = av1enc_sad_int_16x16_win(src_y16, ref_y, lx0, ly0, r, c, lim, 1u) + pen;
        int dr = r * 8 - pred_y_q3, dc = c * 8 - pred_x_q3;
        int len = (dr < 0 ? -dr : dr) + (dc < 0 ? -dc : dc);
        if (cost < best_cost || (cost == best_cost && len < best_len)) {
            best_cost = cost; best_len = len; best_r = r; best_c = c;
        }
    }

    static const int8_t dirs[4][2] = { {-1, 0}, {1, 0}, {0, -1}, {0, 1} };
    for (int it = 0; it < 6; ++it) {
        int nr = best_r, nc = best_c;
        uint32_t ncost = best_cost;
        int nlen = best_len;
        for (int d = 0; d < 4; ++d) {
            int tr = best_r + dirs[d][0], tc = best_c + dirs[d][1];
            if (tr < -16 || tr > 16 || tc < -16 || tc > 16) continue;
            uint64_t bit = 1ULL << (unsigned)(tc + 16);
            if (visited[tr + 16] & bit) continue;
            visited[tr + 16] |= bit;
            uint32_t pen = mv_weight * av1enc_est_mv_diff_bits(tr * 8 - pred_y_q3, tc * 8 - pred_x_q3, allow_hp);
            if (pen > ncost) continue;
            uint32_t cost = av1enc_sad_int_16x16_win(src_y16, ref_y, lx0, ly0, tr, tc, ncost - pen, 1u) + pen;
            int dr = tr * 8 - pred_y_q3, dc = tc * 8 - pred_x_q3;
            int len = (dr < 0 ? -dr : dr) + (dc < 0 ? -dc : dc);
            if (cost < ncost || (cost == ncost && len < nlen)) {
                ncost = cost; nlen = len; nr = tr; nc = tc;
            }
        }
        if (ncost < best_cost) { best_cost = ncost; best_len = nlen; best_r = nr; best_c = nc; }
        else break;
    }

    int br = best_r * 8, bc = best_c * 8;
    if (!enable_subpel) {
        *out_y_q3 = br; *out_x_q3 = bc;
        return;
    }

    /* Re-score integer winner on matched 8 even rows before subpel refinement. */
    {
        uint32_t pen0 = mv_weight * av1enc_est_mv_diff_bits(br - pred_y_q3, bc - pred_x_q3, allow_hp);
        best_cost = av1enc_sad_int_16x16_win(src_y16, ref_y, lx0, ly0, best_r, best_c, ~0u, 2u) + pen0;
    }

    static const int8_t ord[3] = { 0, -1, 1 };
    const int steps[3] = { 4, 2, 1 };
    int nsteps = allow_hp ? 3 : 2;
    for (int si = 0; si < nsteps; ++si) {
        int st = steps[si];
        int nr = br, nc = bc;
        uint32_t ncost = best_cost;
        int nlen = best_len;
        for (int dci = 0; dci < 3; ++dci) {
            int dc = ord[dci];
            int tc = bc + dc * st;
            if (tc < -128 || tc > 128) continue;
            for (int dri = 0; dri < 3; ++dri) {
                int dr = ord[dri];
                if ((dr == 0 && dc == 0) || (st <= 2 && dr != 0 && dc != 0)) continue;
                int tr = br + dr * st;
                if (tr < -128 || tr > 128) continue;
                uint32_t pen = mv_weight * av1enc_est_mv_diff_bits(tr - pred_y_q3, tc - pred_x_q3, allow_hp);
                if (pen > ncost) continue;
                uint32_t cost = av1enc_sad_bilin_16x16_win(src_y16, ref_y, lx0, ly0, tr, tc, ncost - pen) + pen;
                int ddr = tr - pred_y_q3, ddc = tc - pred_x_q3;
                int len = (ddr < 0 ? -ddr : ddr) + (ddc < 0 ? -ddc : ddc);
                if (cost < ncost || (cost == ncost && len < nlen)) {
                    ncost = cost; nlen = len; nr = tr; nc = tc;
                }
            }
        }
        best_cost = ncost; best_len = nlen; br = nr; bc = nc;
    }

    *out_y_q3 = br;
    *out_x_q3 = bc;
}

#endif /* AV1ENC_NO_MC_ME */

/* 1D 8-point forward DCT (exact transpose/dual of AV1 Section 7.13.2.4 IDCT8). */
static inline void av1enc_fdct8_1d(const int32_t in[8], int32_t out[8]) {
    /* Stage 1: outer butterflies */
    int32_t a0 = in[0] + in[7], a7 = in[0] - in[7];
    int32_t a1 = in[1] + in[6], a6 = in[1] - in[6];
    int32_t a2 = in[2] + in[5], a5 = in[2] - in[5];
    int32_t a3 = in[3] + in[4], a4 = in[3] - in[4];

    /* Even part (a0..a3 -> out[0, 2, 4, 6]) */
    int32_t b0 = a0 + a3, b3 = a0 - a3;
    int32_t b1 = a1 + a2, b2 = a1 - a2;
    out[0] = av1enc_round12((b0 + b1) * 2896);
    out[4] = av1enc_round12((b0 - b1) * 2896);
    out[2] = av1enc_round12(b3 * 3784 + b2 * 1567);
    out[6] = av1enc_round12(b3 * 1567 - b2 * 3784);

    /* Odd part (a4..a7 -> out[1, 3, 5, 7]) */
    int32_t c5 = av1enc_round12((a6 - a5) * 2896);
    int32_t c6 = av1enc_round12((a6 + a5) * 2896);
    int32_t d4 = a4 + c5, d5 = a4 - c5;
    int32_t d7 = a7 + c6, d6 = a7 - c6;
    out[1] = av1enc_round12(d7 * 4017 + d4 * 799);
    out[7] = av1enc_round12(d7 * 799 - d4 * 4017);
    out[5] = av1enc_round12(d6 * 2276 + d5 * 3406);
    out[3] = av1enc_round12(d6 * 3406 - d5 * 2276);
}

/* 1D 8-point inverse DCT (AV1 Section 7.13.2.4 bit-exact). */
static inline void av1enc_idct8_1d(const int32_t in[8], int32_t out[8]) {
    /* Bit-reversed inputs: t0=in[0], t1=in[4], t2=in[2], t3=in[6], t4=in[1], t5=in[5], t6=in[3], t7=in[7] */
    int32_t t0 = in[0], t1 = in[4], t2 = in[2], t3 = in[6];
    int32_t t4 = in[1], t5 = in[5], t6 = in[3], t7 = in[7];

    /* Rotate(4,7, 56, 0): c=799, s=4017 */
    int32_t u4 = av1enc_round12(t4 * 799 - t7 * 4017);
    int32_t u7 = av1enc_round12(t4 * 4017 + t7 * 799);
    /* Rotate(5,6, 24, 0): c=3406, s=2276 */
    int32_t u5 = av1enc_round12(t5 * 3406 - t6 * 2276);
    int32_t u6 = av1enc_round12(t5 * 2276 + t6 * 3406);
    /* Rotate(0,1, 32, 1): c=2896, s=2896, swap=1 */
    int32_t u0 = av1enc_round12((t0 + t1) * 2896);
    int32_t u1 = av1enc_round12((t0 - t1) * 2896);
    /* Rotate(2,3, 48, 0): c=1567, s=3784 */
    int32_t u2 = av1enc_round12(t2 * 1567 - t3 * 3784);
    int32_t u3 = av1enc_round12(t2 * 3784 + t3 * 1567);

    /* Butterflies (4,5,0) and (6,7,1) */
    int32_t v4 = av1enc_clip16(u4 + u5), v5 = av1enc_clip16(u4 - u5);
    int32_t v7 = av1enc_clip16(u6 + u7), v6 = av1enc_clip16(u7 - u6);
    /* Butterflies (0,3,0) and (1,2,0) */
    int32_t v0 = av1enc_clip16(u0 + u3), v3 = av1enc_clip16(u0 - u3);
    int32_t v1 = av1enc_clip16(u1 + u2), v2 = av1enc_clip16(u1 - u2);
    /* Rotate(6,5, 32, 1): swap=1 -> w6=(v6+v5)*2896, w5=(v6-v5)*2896 */
    int32_t w6 = av1enc_round12((v6 + v5) * 2896);
    int32_t w5 = av1enc_round12((v6 - v5) * 2896);

    /* Final butterflies (0,7), (1,6), (2,5), (3,4) */
    out[0] = av1enc_clip16(v0 + v7);
    out[7] = av1enc_clip16(v0 - v7);
    out[1] = av1enc_clip16(v1 + w6);
    out[6] = av1enc_clip16(v1 - w6);
    out[2] = av1enc_clip16(v2 + w5);
    out[5] = av1enc_clip16(v2 - w5);
    out[3] = av1enc_clip16(v3 + v4);
    out[4] = av1enc_clip16(v3 - v4);
}

/* Complete 8x8 DCT_DCT forward + quant + dequant + inverse + recon (matches SFPU bit-for-bit). */
static inline void av1enc_block_8x8(const uint8_t src[64], const uint8_t pred[64],
                                    uint32_t dc_q, uint32_t ac_q,
                                    int16_t levels[64], uint8_t recon[64]) {
    const uint32_t dc_bias = av1enc_quant_bias(dc_q), ac_bias = av1enc_quant_bias(ac_q);
    const uint32_t dc_rec = av1enc_recip24(dc_q), ac_rec = av1enc_recip24(ac_q);
    int32_t tmp[64], coeff[64], dq[64];

    /* Forward horizontal: input << 2, row shift (v + 1) >> 1 */
    for (int r = 0; r < 8; ++r) {
        int32_t in[8], out[8];
        for (int c = 0; c < 8; ++c) in[c] = ((int32_t)src[r * 8 + c] - (int32_t)pred[r * 8 + c]) << 2;
        av1enc_fdct8_1d(in, out);
        for (int c = 0; c < 8; ++c) tmp[r * 8 + c] = (out[c] + 1) >> 1;
    }
    /* Forward vertical */
    for (int c = 0; c < 8; ++c) {
        int32_t in[8], out[8];
        for (int r = 0; r < 8; ++r) in[r] = tmp[r * 8 + c];
        av1enc_fdct8_1d(in, out);
        for (int r = 0; r < 8; ++r) coeff[r * 8 + c] = out[r];
    }
    /* Quantize + dequantize */
    for (int i = 0; i < 64; ++i) {
        int32_t qv = av1enc_quant_scalar(coeff[i], i ? ac_bias : dc_bias, i ? ac_rec : dc_rec);
        levels[i] = (int16_t)qv;
        dq[i] = av1enc_dequant_scalar(qv, i ? ac_q : dc_q);
    }
    /* Inverse horizontal (AV1 §7.13 TX_8X8: row_shift = 1) */
    for (int r = 0; r < 8; ++r) {
        int32_t out[8];
        av1enc_idct8_1d(dq + r * 8, out);
        for (int c = 0; c < 8; ++c) tmp[r * 8 + c] = av1enc_clip16((out[c] + 1) >> 1);
    }
    /* Inverse vertical: (v + 8) >> 4 + pred + clip8 */
    for (int c = 0; c < 8; ++c) {
        int32_t in[8], out[8];
        for (int r = 0; r < 8; ++r) in[r] = tmp[r * 8 + c];
        av1enc_idct8_1d(in, out);
        for (int r = 0; r < 8; ++r) {
            int32_t res = (out[r] + 8) >> 4;
            recon[r * 8 + c] = av1enc_clip8((int32_t)pred[r * 8 + c] + res);
        }
    }
}

static inline uint32_t av1enc_est_bits_8x8(const int16_t levels[64]) {
    unsigned eob = 0;
    for (int c = 63; c >= 0; --c) {
        if (levels[av1enc_scan_8x8[c]] != 0) { eob = (unsigned)(c + 1); break; }
    }
    if (!eob) return 1u;
    uint32_t bits = 6u; /* txb_skip=0 + eob */
    for (unsigned c = 0; c < eob; ++c) {
        int32_t v = levels[av1enc_scan_8x8[c]];
        if (!v) {
            bits += 1u;
        } else {
            uint32_t mag = (uint32_t)(v < 0 ? -v : v);
            bits += 3u; /* base + sign */
            if (mag > 2u) bits += (mag < 15u) ? (mag - 1u) : (14u + 2u * av1enc_log2(mag - 14u));
        }
    }
    return bits;
}

static inline uint32_t av1enc_est_mv_comp_bits(int32_t diff_q3) {
    if (diff_q3 == 0) return 0u;
    uint32_t mag = (uint32_t)(diff_q3 < 0 ? -diff_q3 : diff_q3);
    uint32_t m = (mag - 1u) >> 3;
    if (m < 2u) return 5u;
    return 6u + 2u * av1enc_log2(m);
}

#endif
