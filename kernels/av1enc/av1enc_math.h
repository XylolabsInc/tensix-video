#ifndef AV1ENC_MATH_H
#define AV1ENC_MATH_H
#include <stdint.h>
#include "av1enc_tables.h"

/* AV1 Spec v1.0.0 Stage A2 8x8 intra pred, 16x16 luma / odd-luma 8-tap regular chroma MC,
 * 8x8 DCT/IDCT, and SFPMUL24-matched quant/dequant + integer RDO helpers. */

enum { AV1ENC_DC = 0, AV1ENC_V = 1, AV1ENC_H = 2 };
enum { AV1ENC_INTER_GLOBAL = 0, AV1ENC_INTER_NEAREST = 1, AV1ENC_INTER_NEW = 2 };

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
            int tap0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
            for (int c = 0; c < 16; ++c) {
                int a5 = rp[c + 3];
                int s = t1 * tap0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                int h = (s + 4) >> 3;
                dp[c] = av1enc_clip8((h + 8) >> 4);
                tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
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
            int tap0 = rp[-208], a1 = rp[-104], a2 = rp[0], a3 = rp[104], a4 = rp[208];
            const uint8_t *np = rp + 312;
            for (int r = 0; r < 16; ++r) {
                int a5 = *np; np += 104;
                int s = t1 * tap0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                *dp = av1enc_clip8((s + 64) >> 7);
                dp += 16;
                tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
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
        int tap0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
        for (int c = 0; c < 16; ++c) {
            int a5 = rp[c + 3];
            int s = h1 * tap0 + h2 * a1 + h3 * a2 + h4 * a3 + h5 * a4 + h6 * a5;
            dp[c] = (int16_t)((s + 4) >> 3); /* InterRound0 = 3 */
            tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
    const int16_t *tv = av1enc_subpel_taps[pr];
    const int v1 = tv[1], v2 = tv[2], v3 = tv[3], v4 = tv[4], v5 = tv[5], v6 = tv[6];
    for (int c = 0; c < 16; ++c) {
        uint8_t *dp = dst + c;
        int tap0 = tmp[0][c], a1 = tmp[1][c], a2 = tmp[2][c], a3 = tmp[3][c], a4 = tmp[4][c];
        for (int r = 0; r < 16; ++r) {
            int a5 = tmp[r + 5][c];
            int s = v1 * tap0 + v2 * a1 + v3 * a2 + v4 * a3 + v5 * a4 + v6 * a5;
            *dp = av1enc_clip8((s + 1024) >> 11); /* InterRound1 = 11 */
            dp += 16;
            tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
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
            int tap0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
            for (int c = 0; c < 8; ++c) {
                int a5 = rp[c + 3];
                int s = t1 * tap0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                int h = (s + 4) >> 3;
                dp[c] = av1enc_clip8((h + 8) >> 4);
                tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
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
            int tap0 = rp[-112], a1 = rp[-56], a2 = rp[0], a3 = rp[56], a4 = rp[112];
            const uint8_t *np = rp + 168;
            for (int r = 0; r < 8; ++r) {
                int a5 = *np; np += 56;
                int s = t1 * tap0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
                *dp = av1enc_clip8((s + 64) >> 7);
                dp += 8;
                tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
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
        int tap0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
        for (int c = 0; c < 8; ++c) {
            int a5 = rp[c + 3];
            int s = h1 * tap0 + h2 * a1 + h3 * a2 + h4 * a3 + h5 * a4 + h6 * a5;
            dp[c] = (int16_t)((s + 4) >> 3); /* InterRound0 = 3 */
            tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
    const int16_t *tv = av1enc_subpel_taps[pr];
    const int v1 = tv[1], v2 = tv[2], v3 = tv[3], v4 = tv[4], v5 = tv[5], v6 = tv[6];
    for (int c = 0; c < 8; ++c) {
        uint8_t *dp = dst + c;
        int tap0 = tmp[0][c], a1 = tmp[1][c], a2 = tmp[2][c], a3 = tmp[3][c], a4 = tmp[4][c];
        for (int r = 0; r < 8; ++r) {
            int a5 = tmp[r + 5][c];
            int s = v1 * tap0 + v2 * a1 + v3 * a2 + v4 * a3 + v5 * a4 + v6 * a5;
            *dp = av1enc_clip8((s + 1024) >> 11); /* InterRound1 = 11 */
            dp += 8;
            tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
}

static inline uint32_t av1enc_sad_int_16x16_win(
    const uint8_t src_y16[256], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, int dy, int dx, uint32_t max_sad)
{
    uint32_t sad = 0u;
    const uint8_t *sp = src_y16;
    const uint8_t *rp = &ref_y[(unsigned)((int)ly0 + 19 + dy) * 104u + (unsigned)((int)lx0 + 19 + dx)];
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; c += 4) {
            int d0 = (int)sp[c + 0] - (int)rp[c + 0];
            int d1 = (int)sp[c + 1] - (int)rp[c + 1];
            int d2 = (int)sp[c + 2] - (int)rp[c + 2];
            int d3 = (int)sp[c + 3] - (int)rp[c + 3];
            sad += (uint32_t)(d0 < 0 ? -d0 : d0) + (uint32_t)(d1 < 0 ? -d1 : d1)
                 + (uint32_t)(d2 < 0 ? -d2 : d2) + (uint32_t)(d3 < 0 ? -d3 : d3);
        }
        if (sad > max_sad) return sad;
        sp += 16;
        rp += 104;
    }
    return sad;
}

/* 6-tap 1-load/px rotating-ring horizontal filter (AV1 regular taps 0 and 7 are always 0). */
static __attribute__((noinline, unused)) void av1enc_fill_hstrip_16(
    const uint8_t ref_y[104 * 104], unsigned lx0, unsigned ly0,
    int ic, int pc, int base_ir, int nrows, int16_t hstrip[23][16])
{
    const uint8_t *rp = &ref_y[(unsigned)((int)ly0 + 19 + base_ir) * 104u + (unsigned)((int)lx0 + 19 + ic)];
    if (pc == 8) {
        for (int r = 0; r < nrows; ++r) {
            int16_t *dp = hstrip[r];
            int tap0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
            for (int c = 0; c < 16; ++c) {
                int a5 = rp[c + 3];
                int s = 2 * (tap0 + a5) - 14 * (a1 + a4) + 76 * (a2 + a3);
                dp[c] = (int16_t)((s + 4) >> 3);
                tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
            rp += 104;
        }
        return;
    }
    const int16_t *th = av1enc_subpel_taps[pc];
    const int t1 = th[1], t2 = th[2], t3 = th[3], t4 = th[4], t5 = th[5], t6 = th[6];
    for (int r = 0; r < nrows; ++r) {
        int16_t *dp = hstrip[r];
        int tap0 = rp[-2], a1 = rp[-1], a2 = rp[0], a3 = rp[1], a4 = rp[2];
        for (int c = 0; c < 16; ++c) {
            int a5 = rp[c + 3];
            int s = t1 * tap0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5;
            dp[c] = (int16_t)((s + 4) >> 3); /* InterRound0 = 3 */
            tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
        rp += 104;
    }
}

/* 6-tap 1-load/px column-major rotating-ring vertical SAD with strict early-out. */
static __attribute__((noinline, unused)) uint32_t av1enc_sad_subpel_16x16(
    const uint8_t src_y16[256], const uint8_t *ref_u8, const int16_t *hstrip,
    int pr, int pc, uint32_t max_sad)
{
    uint32_t sad = 0u;
    if (pc == 0) {
        if (pr == 0) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t *sp = src_y16 + r * 16;
                const uint8_t *rp = ref_u8 + r * 104;
                for (int c = 0; c < 16; ++c) {
                    int d = (int)sp[c] - (int)rp[c];
                    sad += (uint32_t)(d < 0 ? -d : d);
                }
                if (sad > max_sad) return sad;
            }
            return sad;
        }
        const int16_t *tv = av1enc_subpel_taps[pr];
        const int t1 = tv[1], t2 = tv[2], t3 = tv[3], t4 = tv[4], t5 = tv[5], t6 = tv[6];
        for (int c = 0; c < 16; ++c) {
            const uint8_t *sp = src_y16 + c;
            const uint8_t *rp = ref_u8 + c;
            int tap0 = rp[-208], a1 = rp[-104], a2 = rp[0], a3 = rp[104], a4 = rp[208];
            const uint8_t *np = rp + 312;
            for (int r = 0; r < 16; ++r) {
                int a5 = *np; np += 104;
                int s = (pr == 8) ? (2 * (tap0 + a5) - 14 * (a1 + a4) + 76 * (a2 + a3))
                                  : (t1 * tap0 + t2 * a1 + t3 * a2 + t4 * a3 + t5 * a4 + t6 * a5);
                int p = (s + 64) >> 7;
                if (p < 0) p = 0; else if (p > 255) p = 255;
                int d = (int)*sp - p; sp += 16;
                sad += (uint32_t)(d < 0 ? -d : d);
                tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
            if (sad > max_sad) return sad;
        }
        return sad;
    }
    if (pr == 0) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t *sp = src_y16 + r * 16;
            const int16_t *hp = hstrip + r * 16;
            for (int c = 0; c < 16; ++c) {
                int p = (hp[c] + 8) >> 4;
                if (p < 0) p = 0; else if (p > 255) p = 255;
                int d = (int)sp[c] - p;
                sad += (uint32_t)(d < 0 ? -d : d);
            }
            if (sad > max_sad) return sad;
        }
        return sad;
    }
    const int16_t *tv = av1enc_subpel_taps[pr];
    const int v1 = tv[1], v2 = tv[2], v3 = tv[3], v4 = tv[4], v5 = tv[5], v6 = tv[6];
    for (int c = 0; c < 16; ++c) {
        const uint8_t *sp = src_y16 + c;
        const int16_t *hp = hstrip + c;
        int tap0 = hp[-32], a1 = hp[-16], a2 = hp[0], a3 = hp[16], a4 = hp[32];
        const int16_t *np = hp + 48;
        for (int r = 0; r < 16; ++r) {
            int a5 = *np; np += 16;
            int s = (pr == 8) ? (2 * (tap0 + a5) - 14 * (a1 + a4) + 76 * (a2 + a3))
                              : (v1 * tap0 + v2 * a1 + v3 * a2 + v4 * a3 + v5 * a4 + v6 * a5);
            int p = (s + 1024) >> 11;
            if (p < 0) p = 0; else if (p > 255) p = 255;
            int d = (int)*sp - p; sp += 16;
            sad += (uint32_t)(d < 0 ? -d : d);
            tap0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
        if (sad > max_sad) return sad;
    }
    return sad;
}

/* Integer axial diamond [-16,+16] + half(8-nbr)/quarter(4-nbr)/eighth(4-nbr) subpel on 104x104 window. */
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
        uint32_t cost = av1enc_sad_int_16x16_win(src_y16, ref_y, lx0, ly0, r, c, lim) + pen;
        int dr = r * 8 - pred_y_q3, dc = c * 8 - pred_x_q3;
        int len = (dr < 0 ? -dr : dr) + (dc < 0 ? -dc : dc);
        if (cost < best_cost || (cost == best_cost && len < best_len)) {
            best_cost = cost; best_len = len; best_r = r; best_c = c;
        }
    }

    static const int8_t dirs[4][2] = { {-1, 0}, {1, 0}, {0, -1}, {0, 1} };
    for (;;) {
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
            uint32_t cost = av1enc_sad_int_16x16_win(src_y16, ref_y, lx0, ly0, tr, tc, ncost - pen) + pen;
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

    static const int8_t ord[3] = { 0, -1, 1 };
    const int steps[3] = { 4, 2, 1 };
    int nsteps = allow_hp ? 3 : 2;
    int16_t hstrip[23][16];

    for (int si = 0; si < nsteps; ++si) {
        int st = steps[si];
        int nr = br, nc = bc;
        uint32_t ncost = best_cost;
        int nlen = best_len;
        for (int dci = 0; dci < 3; ++dci) {
            int dc = ord[dci];
            int tc = bc + dc * st;
            if (tc < -128 || tc > 128) continue;
            int trs[3], ntrs = 0;
            uint32_t pens[3];
            int min_ir = 999, max_ir = -999, any_v = 0;
            for (int dri = 0; dri < 3; ++dri) {
                int dr = ord[dri];
                if ((dr == 0 && dc == 0) || (st <= 2 && dr != 0 && dc != 0)) continue;
                int tr = br + dr * st;
                if (tr < -128 || tr > 128) continue;
                uint32_t pen = mv_weight * av1enc_est_mv_diff_bits(tr - pred_y_q3, tc - pred_x_q3, allow_hp);
                if (pen > ncost) continue;
                trs[ntrs] = tr;
                pens[ntrs++] = pen;
                int ir = tr >> 3;
                if (ir < min_ir) min_ir = ir;
                if (ir > max_ir) max_ir = ir;
                if (tr & 7) any_v = 1;
            }
            if (ntrs == 0) continue;
            int ic = tc >> 3, pc = (tc & 7) << 1;
            int pad_lo = any_v ? 2 : 0, pad_hi = any_v ? 3 : 0;
            int base_ir = min_ir - pad_lo;
            if (pc != 0) {
                int nrows = (max_ir - min_ir) + 16 + pad_lo + pad_hi;
                av1enc_fill_hstrip_16(ref_y, lx0, ly0, ic, pc, base_ir, nrows, hstrip);
            }
            for (int ti = 0; ti < ntrs; ++ti) {
                uint32_t pen = pens[ti];
                if (pen > ncost) continue;
                int tr = trs[ti];
                int ir = tr >> 3, pr = (tr & 7) << 1;
                const uint8_t *ref_p = &ref_y[(unsigned)((int)ly0 + 19 + ir) * 104u + (unsigned)((int)lx0 + 19 + ic)];
                const int16_t *hp = &hstrip[ir - base_ir][0];
                uint32_t cost = av1enc_sad_subpel_16x16(src_y16, ref_p, hp, pr, pc, ncost - pen) + pen;
                int dr = tr - pred_y_q3, dcc = tc - pred_x_q3;
                int len = (dr < 0 ? -dr : dr) + (dcc < 0 ? -dcc : dcc);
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
    int32_t tap0 = in[0] + in[7], a7 = in[0] - in[7];
    int32_t a1 = in[1] + in[6], a6 = in[1] - in[6];
    int32_t a2 = in[2] + in[5], a5 = in[2] - in[5];
    int32_t a3 = in[3] + in[4], a4 = in[3] - in[4];

    /* Even part (tap0..a3 -> out[0, 2, 4, 6]) */
    int32_t b0 = tap0 + a3, b3 = tap0 - a3;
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
    for (unsigned c = 0; c < 64u; ++c)
        if (levels[av1enc_scan_8x8[c]] != 0) eob = c + 1u;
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
