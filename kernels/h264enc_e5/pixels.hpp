// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "encoder.hpp"

namespace h264enc {

inline int minimum(int a, int b) { return a < b ? a : b; }
inline int maximum(int a, int b) { return a > b ? a : b; }
inline int magnitude(int x) { const int m = x >> 31; return (x ^ m) - m; }
inline int clamp_int(int x, int lo, int hi) { return minimum(hi, maximum(lo, x)); }
inline uint8_t clip_u8(int x) { return uint8_t(clamp_int(x, 0, 255)); }

inline int median3(int a, int b, int c) {
    return maximum(minimum(a, b), minimum(maximum(a, b), c));
}

// Floor division and nearest rounding with half steps toward positive infinity.
inline int floor_shift(int x, unsigned bits) {
    return x < 0 ? -1 - ((-1 - x) >> bits) : x >> bits;
}
inline int round_shift(int x, unsigned bits) {
    return floor_shift(x + (1 << (bits - 1)), bits);
}

inline int chroma_qp(int qp) {
    constexpr uint8_t curve[]{29,30,31,32,32,33,34,34,35,35,36,36,
                              37,37,37,38,38,38,39,39,39,39};
    return qp < 30 ? qp : curve[qp - 30];
}

inline unsigned ue_bits(unsigned v) {
    const unsigned code = v + 1;
    const unsigned w = 32 - unsigned(__builtin_clz(code));
    return 2 * w - 1;
}

inline unsigned se_bits(int v) {
    const unsigned a = unsigned(magnitude(v));
    if (a <= 128u) return 63u - 2u * unsigned(__builtin_clz(a + 1u));
    return ue_bits(v <= 0 ? unsigned(-2 * v) : unsigned(2 * v - 1));
}

enum Mode : unsigned { dc, horizontal, vertical, plane };

inline unsigned edge_sum(const uint8_t *edge, unsigned span) {
    unsigned sum = 0;
    for (unsigned i = 0; i < span; ++i)
        sum += edge[i];
    return sum;
}

inline void predict(uint8_t *dst, unsigned span, Mode mode,
                    const uint8_t *top, const uint8_t *left, int top_left = -1) {
    if (mode == plane) {
        const int half = int(span >> 1);
        int H = 0, V = 0;
        for (int i = 0; i < half - 1; ++i) {
            H += (i + 1) * (int(top[half + i]) - int(top[half - 2 - i]));
            V += (i + 1) * (int(left[half + i]) - int(left[half - 2 - i]));
        }
        H += half * (int(top[span - 1]) - top_left);
        V += half * (int(left[span - 1]) - top_left);
        const int a = 16 * (int(top[span - 1]) + int(left[span - 1]));
        const int b = span == 16 ? ((5 * H + 32) >> 6) : ((17 * H + 16) >> 5);
        const int c = span == 16 ? ((5 * V + 32) >> 6) : ((17 * V + 16) >> 5);
        const int shift = half - 1;
        for (int y = 0; y < int(span); ++y) {
            for (int x = 0; x < int(span); ++x) {
                dst[y * int(span) + x] = clip_u8((a + b * (x - shift) + c * (y - shift) + 16) >> 5);
            }
        }
        return;
    }
    const unsigned groups = span == 16 ? 1 : 2;
    const unsigned step = span / groups;
    for (unsigned gy = 0; gy < groups; ++gy) {
        for (unsigned gx = 0; gx < groups; ++gx) {
            unsigned avg = 128;
            if (mode == dc) {
                bool use_top = top && (!left || !gy || gx);
                bool use_left = left && (!top || !gx || gy);
                unsigned n = step * (unsigned(use_top) + unsigned(use_left));
                if (n) {
                    unsigned sum = 0;
                    if (use_top) sum += edge_sum(top + step * gx, step);
                    if (use_left) sum += edge_sum(left + step * gy, step);
                    avg = (sum + n / 2) / n;
                }
            }
            for (unsigned y = gy * step; y < (gy + 1) * step; ++y) {
                for (unsigned x = gx * step; x < (gx + 1) * step; ++x) {
                    dst[y * span + x] = mode == horizontal ? left[y]
                                      : mode == vertical ? top[x] : avg;
                }
            }
        }
    }
}

template<class Scalar>
inline void forward_line(const Scalar *x, Scalar *y) {
    Scalar a = x[0] + x[3], b = x[1] + x[2];
    Scalar c = x[1] - x[2], d = x[0] - x[3];
    y[0] = a + b;
    y[1] = d + d + c;
    y[2] = a - b;
    y[3] = d - c - c;
}

template<class Scalar, class Half>
inline void inverse_line(const Scalar *x, Scalar *y, Half half) {
    const Scalar a = x[0] + x[2], b = x[0] - x[2];
    const Scalar c = half(x[1]) - x[3], d = x[1] + half(x[3]);
    y[0] = a + d;
    y[1] = b + c;
    y[2] = b - c;
    y[3] = a - d;
}

template<class Scalar>
inline void hadamard_line(const Scalar *x, Scalar *y, unsigned span) {
    const Scalar a = x[0] + x[1], b = x[0] - x[1];
    if (span == 2) {
        y[0] = a;
        y[1] = b;
        return;
    }
    const Scalar c = x[2] + x[3], d = x[2] - x[3];
    y[0] = a + c;
    y[1] = a - c;
    y[2] = b - d;
    y[3] = b + d;
}

template<class Transform>
inline void separable(int *block, unsigned span, Transform line) {
    int input[4], output[4];
    for (unsigned y = 0; y < span; ++y) {
        line(block + span * y, output);
        for (unsigned x = 0; x < span; ++x)
            block[span * y + x] = output[x];
    }
    for (unsigned x = 0; x < span; ++x) {
        for (unsigned y = 0; y < span; ++y)
            input[y] = block[span * y + x];
        line(input, output);
        for (unsigned y = 0; y < span; ++y)
            block[span * y + x] = output[y];
    }
}

inline void hadamard(int *block, unsigned span) {
    separable(block, span, [span](const int *x, int *y) {
        hadamard_line(x, y, span);
    });
}

// The three columns are even/even, odd/odd and mixed coordinates.
inline constexpr int multiplier[6][3] = {
    {13107,5243,8066}, {11916,4660,7490}, {10082,4194,6554},
    {9362,3647,5825}, {8192,3355,5243}, {7282,2893,4559},
};
inline constexpr int inverse_multiplier[6][3] = {
    {10,16,13}, {11,18,14}, {13,20,16}, {14,23,18}, {16,25,20}, {18,29,23},
};

inline unsigned coefficient_class(unsigned i) {
    const unsigned x = i & 1, y = (i >> 2) & 1;
    return x == y ? x : 2;
}

inline int level_bound(int level) {
    // The largest signed magnitude that always fits the Baseline/Main level prefix.
    return minimum(2063, maximum(-2063, level));
}

inline constexpr uint32_t h264_rdo_lambda[52] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 2, 2, 2, 3, 4, 5,
    6, 7, 9, 11, 14, 17, 22, 27, 34, 43,
    54, 68, 86, 108, 136, 171, 216, 272, 343, 432,
    544, 686, 864, 1089, 1372, 1728, 2178, 2744, 3457, 4356,
    5488, 6914
};
inline constexpr uint32_t h264_sad_lambda[52] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2,
    2, 3, 3, 3, 4, 4, 5, 5, 6, 7,
    7, 8, 9, 10, 12, 13, 15, 16, 19, 21,
    23, 26, 29, 33, 37, 42, 47, 52, 59, 66,
    74, 83
};
inline constexpr uint8_t h264_zigzag[16] = {
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15
};

inline MotionInfo make_motion_uniform(int qx, int qy, uint8_t is_inter) {
    const int16_t x = int16_t(qx), y = int16_t(qy);
    return {{x, x, x, x}, {y, y, y, y}, is_inter, {0, 0, 0}};
}

inline int quantize_dz(int value, int factor, unsigned shift, unsigned dz_1024) {
    const uint32_t mag = uint32_t(magnitude(value));
    const uint32_t bias = (dz_1024 << (shift - 10u));
    const int level = int((mag * uint32_t(factor) + bias) >> shift);
    return level_bound(value < 0 ? -level : level);
}

inline int quantize(int value, int factor, unsigned shift) {
    return quantize_dz(value, factor, shift, 341u);
}

inline int quantize_chroma_inter(int value, int factor, unsigned shift) {
    return quantize_dz(value, factor, shift, 341u);
}

inline unsigned satd_4x4_diff(const int d[16]) {
    int t[16];
    for (unsigned r = 0; r < 4; ++r) {
        const int a0 = d[r * 4 + 0] + d[r * 4 + 2];
        const int a1 = d[r * 4 + 1] + d[r * 4 + 3];
        const int a2 = d[r * 4 + 0] - d[r * 4 + 2];
        const int a3 = d[r * 4 + 1] - d[r * 4 + 3];
        t[r * 4 + 0] = a0 + a1;
        t[r * 4 + 1] = a2 + a3;
        t[r * 4 + 2] = a0 - a1;
        t[r * 4 + 3] = a2 - a3;
    }
    unsigned s = 0;
    for (unsigned c = 0; c < 4; ++c) {
        const int b0 = t[0 * 4 + c] + t[2 * 4 + c];
        const int b1 = t[1 * 4 + c] + t[3 * 4 + c];
        const int b2 = t[0 * 4 + c] - t[2 * 4 + c];
        const int b3 = t[1 * 4 + c] - t[3 * 4 + c];
        s += unsigned(magnitude(b0 + b1) + magnitude(b2 + b3) +
                      magnitude(b0 - b1) + magnitude(b2 - b3));
    }
    return (s + 1u) >> 1;
}

__attribute__((always_inline))
inline unsigned satd_4x4_from_rows(int d00, int d01, int d02, int d03,
                                   int d10, int d11, int d12, int d13,
                                   int d20, int d21, int d22, int d23,
                                   int d30, int d31, int d32, int d33) {
    const int a00 = d00 + d02, a01 = d01 + d03, a02 = d00 - d02, a03 = d01 - d03;
    const int t00 = a00 + a01, t01 = a02 + a03, t02 = a00 - a01, t03 = a02 - a03;
    const int a10 = d10 + d12, a11 = d11 + d13, a12 = d10 - d12, a13 = d11 - d13;
    const int t10 = a10 + a11, t11 = a12 + a13, t12 = a10 - a11, t13 = a12 - a13;
    const int a20 = d20 + d22, a21 = d21 + d23, a22 = d20 - d22, a23 = d21 - d23;
    const int t20 = a20 + a21, t21 = a22 + a23, t22 = a20 - a21, t23 = a22 - a23;
    const int a30 = d30 + d32, a31 = d31 + d33, a32 = d30 - d32, a33 = d31 - d33;
    const int t30 = a30 + a31, t31 = a32 + a33, t32 = a30 - a31, t33 = a32 - a33;
    unsigned s = 0;
    {
        const int b0 = t00 + t20, b1 = t10 + t30, b2 = t00 - t20, b3 = t10 - t30;
        s += unsigned(magnitude(b0 + b1) + magnitude(b2 + b3) + magnitude(b0 - b1) + magnitude(b2 - b3));
    }
    {
        const int b0 = t01 + t21, b1 = t11 + t31, b2 = t01 - t21, b3 = t11 - t31;
        s += unsigned(magnitude(b0 + b1) + magnitude(b2 + b3) + magnitude(b0 - b1) + magnitude(b2 - b3));
    }
    {
        const int b0 = t02 + t22, b1 = t12 + t32, b2 = t02 - t22, b3 = t12 - t32;
        s += unsigned(magnitude(b0 + b1) + magnitude(b2 + b3) + magnitude(b0 - b1) + magnitude(b2 - b3));
    }
    {
        const int b0 = t03 + t23, b1 = t13 + t33, b2 = t03 - t23, b3 = t13 - t33;
        s += unsigned(magnitude(b0 + b1) + magnitude(b2 + b3) + magnitude(b0 - b1) + magnitude(b2 - b3));
    }
    return (s + 1u) >> 1;
}

__attribute__((noinline, optimize("O2")))
inline unsigned satd_rect(const uint8_t *a, int sa, const uint8_t *b, int sb,
                          unsigned w, unsigned h) {
    unsigned total = 0;
    const uint8_t *ay = a, *by = b;
    const int sa4 = sa << 2, sb4 = sb << 2;
    for (unsigned y = 0; y < h; y += 4, ay += sa4, by += sb4) {
        for (unsigned x = 0; x < w; x += 4) {
            const uint8_t *a0 = ay + x, *b0 = by + x;
            const uint8_t *a1 = a0 + sa, *b1 = b0 + sb;
            const uint8_t *a2 = a1 + sa, *b2 = b1 + sb;
            const uint8_t *a3 = a2 + sa, *b3 = b2 + sb;
            total += satd_4x4_from_rows(
                int(a0[0]) - int(b0[0]), int(a0[1]) - int(b0[1]), int(a0[2]) - int(b0[2]), int(a0[3]) - int(b0[3]),
                int(a1[0]) - int(b1[0]), int(a1[1]) - int(b1[1]), int(a1[2]) - int(b1[2]), int(a1[3]) - int(b1[3]),
                int(a2[0]) - int(b2[0]), int(a2[1]) - int(b2[1]), int(a2[2]) - int(b2[2]), int(a2[3]) - int(b2[3]),
                int(a3[0]) - int(b3[0]), int(a3[1]) - int(b3[1]), int(a3[2]) - int(b3[2]), int(a3[3]) - int(b3[3]));
        }
    }
    return total;
}

__attribute__((noinline, optimize("O2")))
inline unsigned satd_16x16_avg(const uint8_t *src, const uint8_t *pa, int sa,
                               const uint8_t *pb, int sb) {
    unsigned total = 0;
    const uint8_t *sy = src, *ay = pa, *by = pb;
    const int sa4 = sa << 2, sb4 = sb << 2;
    for (int y = 0; y < 16; y += 4, sy += 64, ay += sa4, by += sb4) {
        for (int x = 0; x < 16; x += 4) {
            const uint8_t *s0 = sy + x, *a0 = ay + x, *b0 = by + x;
            const uint8_t *s1 = s0 + 16, *a1 = a0 + sa, *b1 = b0 + sb;
            const uint8_t *s2 = s1 + 16, *a2 = a1 + sa, *b2 = b1 + sb;
            const uint8_t *s3 = s2 + 16, *a3 = a2 + sa, *b3 = b2 + sb;
            total += satd_4x4_from_rows(
                int(s0[0]) - ((int(a0[0]) + int(b0[0]) + 1) >> 1), int(s0[1]) - ((int(a0[1]) + int(b0[1]) + 1) >> 1),
                int(s0[2]) - ((int(a0[2]) + int(b0[2]) + 1) >> 1), int(s0[3]) - ((int(a0[3]) + int(b0[3]) + 1) >> 1),
                int(s1[0]) - ((int(a1[0]) + int(b1[0]) + 1) >> 1), int(s1[1]) - ((int(a1[1]) + int(b1[1]) + 1) >> 1),
                int(s1[2]) - ((int(a1[2]) + int(b1[2]) + 1) >> 1), int(s1[3]) - ((int(a1[3]) + int(b1[3]) + 1) >> 1),
                int(s2[0]) - ((int(a2[0]) + int(b2[0]) + 1) >> 1), int(s2[1]) - ((int(a2[1]) + int(b2[1]) + 1) >> 1),
                int(s2[2]) - ((int(a2[2]) + int(b2[2]) + 1) >> 1), int(s2[3]) - ((int(a2[3]) + int(b2[3]) + 1) >> 1),
                int(s3[0]) - ((int(a3[0]) + int(b3[0]) + 1) >> 1), int(s3[1]) - ((int(a3[1]) + int(b3[1]) + 1) >> 1),
                int(s3[2]) - ((int(a3[2]) + int(b3[2]) + 1) >> 1), int(s3[3]) - ((int(a3[3]) + int(b3[3]) + 1) >> 1));
        }
    }
    return total;
}

inline unsigned decimate_score_block(const int16_t *c, unsigned start) {
    static constexpr uint8_t cost_lut[16] = {3, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int idx = 15;
    while (idx >= int(start) && c[h264_zigzag[idx]] == 0) --idx;
    if (idx < int(start)) return 0;
    unsigned score = 0;
    while (idx >= int(start)) {
        const int v = c[h264_zigzag[idx]];
        if (v > 1 || v < -1) return 9;
        unsigned run = 0;
        --idx;
        while (idx >= int(start) && c[h264_zigzag[idx]] == 0) {
            ++run;
            --idx;
        }
        score += cost_lut[run < 16u ? run : 15u];
        if (score >= 9u) return 9u;
    }
    return score;
}

struct RdoqLumaParams {
    uint32_t lam_d1, lam_d3, lam_d4, lam_d5, bias, qs2_c[3], ac_span[3];
    int m_c[3], im_c[3], ac_bias[3];
    unsigned shift, fshift;
};

inline RdoqLumaParams make_rdoq_luma_params(int qp, unsigned dz_1024) {
    static constexpr uint32_t e_num[3] = {64, 25, 40};
    RdoqLumaParams p;
    const uint32_t lam = h264_rdo_lambda[clamp_int(qp, 0, 51)];
    p.lam_d1 = lam << 8;
    p.lam_d3 = (lam * 3u) << 8;
    p.lam_d4 = (lam * 4u) << 8;
    p.lam_d5 = (lam * 5u) << 8;
    p.shift = 15u + unsigned(qp / 6);
    p.fshift = p.shift - 8u;
    p.bias = dz_1024 << (p.shift - 10u);
    const int power = 1 << (qp / 6);
    const int qm = qp % 6;
    const uint32_t thr1 = (1u << p.shift) - p.bias;
    const uint32_t thr2 = (2u << p.shift) - p.bias;
    for (unsigned c = 0; c < 3; ++c) {
        p.m_c[c] = multiplier[qm][c];
        p.im_c[c] = inverse_multiplier[qm][c] * power;
        const uint32_t qs2 = (((uint32_t(p.im_c[c]) * uint32_t(p.im_c[c])) >> 8) * e_num[c]) >> 6;
        p.qs2_c[c] = qs2;
        uint32_t eff = thr2;
        if (qs2 > 0u) {
            const uint32_t f256_min = (p.lam_d3 / qs2 + 258u) >> 1;
            const uint32_t p1 = f256_min << p.fshift;
            if (p1 < eff) eff = p1;
        }
        if (eff < thr1) eff = thr1;
        const uint32_t ac_min = (eff + uint32_t(p.m_c[c]) - 1u) / uint32_t(p.m_c[c]);
        const int ab = int(ac_min) - 1;
        p.ac_bias[c] = ab;
        p.ac_span[c] = uint32_t(ab) << 1;
    }
    return p;
}

inline void rdoq_block_luma_fast(int16_t * __restrict__ ac, int * __restrict__ blk,
                                 uint8_t &nz_out, unsigned start, const RdoqLumaParams &p) {
    static constexpr uint8_t zz_cls[16] = {
        0, 2, 2, 0, 1, 0, 2, 2, 2, 2, 1, 0, 1, 2, 2, 1
    };
    if (start) ac[0] = 0;
    unsigned nz = 0;
    int last_zz = -1;
    for (int zz = 15; zz >= int(start); --zz) {
        const unsigned i = h264_zigzag[zz];
        const int v = blk[i];
        const unsigned pos = zz_cls[zz];
        if (uint32_t(v + p.ac_bias[pos]) <= p.ac_span[pos]) {
            ac[i] = 0;
            blk[i] = 0;
            continue;
        }
        const uint32_t prod = uint32_t(magnitude(v)) * uint32_t(p.m_c[pos]);
        int lv = level_bound(int((prod + p.bias) >> p.shift));
        if (lv > 0) {
            const int f256 = int(prod >> p.fshift);
            const int diff256 = (f256 << 1) - ((2 * lv - 1) << 8);
            const uint32_t lam_thr = (lv == 1)
                ? ((last_zz < 0) ? (zz > 3 ? p.lam_d5 : p.lam_d4) : p.lam_d3)
                : p.lam_d1;
            if (diff256 <= 0 || uint32_t(diff256) * p.qs2_c[pos] <= lam_thr)
                --lv;
        }
        if (lv > 0) {
            if (last_zz < 0) last_zz = zz;
            const int slv = v < 0 ? -lv : lv;
            ac[i] = int16_t(slv);
            ++nz;
            blk[i] = slv * p.im_c[pos];
        } else {
            ac[i] = 0;
            blk[i] = 0;
        }
    }
    nz_out = uint8_t(nz);
}

inline void rdoq_block_luma(int16_t *ac, int *blk, uint8_t &nz_out, unsigned start,
                            int qp, unsigned dz_1024) {
    const RdoqLumaParams p = make_rdoq_luma_params(qp, dz_1024);
    rdoq_block_luma_fast(ac, blk, nz_out, start, p);
}

// Reference search window for one macroblock (six-tap halo):
// Luma 52x52 (origin of collocated MB at (18, 18), covers qmv in [-64, 64] + 6-tap halo [-2..+3]).
// Chroma 25x25 (origin of collocated MB at (8, 8), covers qmv in [-64, 64] + bilinear +1).
inline constexpr unsigned ref_luma_span = 52;
inline constexpr unsigned ref_luma_origin = 18;
inline constexpr unsigned ref_chroma_span = 25;
inline constexpr unsigned ref_chroma_origin = 8;

struct RefWindow {
    uint8_t y[ref_luma_span * ref_luma_span];
    uint8_t u[ref_chroma_span * ref_chroma_span];
    uint8_t v[ref_chroma_span * ref_chroma_span];
};

// Lightweight zero-copy view into either a RefWindow or a row reference strip.
// Pointers reference collocated MB (0, 0) with valid luma halo [-18..+33] and chroma halo [-8..+16].
struct RefView {
    const uint8_t *y;
    const uint8_t *u;
    const uint8_t *v;
    int y_stride;
    int uv_stride;
};

inline RefView make_ref_view(const RefWindow &r) {
    return {
        r.y + ref_luma_origin * ref_luma_span + ref_luma_origin,
        r.u + ref_chroma_origin * ref_chroma_span + ref_chroma_origin,
        r.v + ref_chroma_origin * ref_chroma_span + ref_chroma_origin,
        int(ref_luma_span),
        int(ref_chroma_span),
    };
}

inline int six_tap_comb(int s05, int s14, int s23) {
    const int t = (s23 << 2) - s14;
    return (t << 2) + t + s05;
}

template<typename T>
inline int six_tap_s(const T *p, int s) {
    return six_tap_comb(int(p[-2 * s]) + int(p[3 * s]),
                        int(p[-s]) + int(p[2 * s]),
                        int(p[0]) + int(p[s]));
}

inline unsigned abs_diff_u8(int a, int b) {
    const int d = a - b;
    const int m = d >> 31;
    return unsigned((d ^ m) - m);
}

inline unsigned fast_sad_u8(const uint8_t *a, const uint8_t *b, unsigned count) {
    unsigned s = 0;
    unsigned i = 0;
    for (; i + 4 <= count; i += 4) {
        s += abs_diff_u8(a[i], b[i]) + abs_diff_u8(a[i + 1], b[i + 1]) +
             abs_diff_u8(a[i + 2], b[i + 2]) + abs_diff_u8(a[i + 3], b[i + 3]);
    }
    for (; i < count; ++i) s += abs_diff_u8(a[i], b[i]);
    return s;
}

inline unsigned fast_sse_u8(const uint8_t *a, const uint8_t *b, unsigned count) {
    unsigned s = 0;
    unsigned i = 0;
    for (; i + 4 <= count; i += 4) {
        const int d0 = int(a[i]) - int(b[i]);
        const int d1 = int(a[i + 1]) - int(b[i + 1]);
        const int d2 = int(a[i + 2]) - int(b[i + 2]);
        const int d3 = int(a[i + 3]) - int(b[i + 3]);
        s += unsigned(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    }
    for (; i < count; ++i) {
        const int d = int(a[i]) - int(b[i]);
        s += unsigned(d * d);
    }
    return s;
}

// ITU-T H.264 clause 8.4.2.2.1: all 16 quarter-pel luma phases (direct from RefView).
inline void inter_predict_luma_qpel(uint8_t *dst, const RefView &ref, int qmv_x, int qmv_y) {
    const int ix = floor_shift(qmv_x, 2);
    const int iy = floor_shift(qmv_y, 2);
    const unsigned fx = unsigned(qmv_x & 3);
    const unsigned fy = unsigned(qmv_y & 3);
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + iy * S + ix;

    if (fx == 0 && fy == 0) {
        for (int y = 0; y < 16; ++y)
            __builtin_memcpy(dst + y * 16, base + y * S, 16);
        return;
    }
    if (fy == 0) {
        if (fx == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *r = base + y * S - 2;
                uint8_t *out = dst + y * 16;
                int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4];
                for (int x = 0; x < 16; ++x) {
                    const int a5 = r[x + 5];
                    out[x] = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                    a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
                }
            }
        } else {
            const int xoff = (fx == 3) ? 1 : 0;
            for (int y = 0; y < 16; ++y) {
                const uint8_t *r = base + y * S - 2;
                uint8_t *out = dst + y * 16;
                int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4];
                for (int x = 0; x < 16; ++x) {
                    const int a5 = r[x + 5];
                    const int b = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                    out[x] = uint8_t(((xoff ? a3 : a2) + b + 1) >> 1);
                    a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
                }
            }
        }
        return;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int x = 0; x < 16; ++x) {
                const uint8_t *p = base - 2 * S + x;
                int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S];
                const uint8_t *np = p + 5 * S;
                uint8_t *out = dst + x;
                for (int y = 0; y < 16; ++y) {
                    const int a5 = *np; np += S;
                    *out = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                    out += 16;
                    a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
                }
            }
        } else {
            const int yoff = (fy == 3) ? 1 : 0;
            for (int x = 0; x < 16; ++x) {
                const uint8_t *p = base - 2 * S + x;
                int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S];
                const uint8_t *np = p + 5 * S;
                uint8_t *out = dst + x;
                for (int y = 0; y < 16; ++y) {
                    const int a5 = *np; np += S;
                    const int h = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                    *out = uint8_t(((yoff ? a3 : a2) + h + 1) >> 1);
                    out += 16;
                    a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
                }
            }
        }
        return;
    }

    if ((fx & 1) && (fy & 1)) {
        const int by_off = (fy == 3) ? S : 0;
        const int hx_off = (fx == 3) ? 1 : 0;
        uint8_t b_buf[256];
        for (int y = 0; y < 16; ++y) {
            const uint8_t *r = base + y * S + by_off - 2;
            uint8_t *bo = b_buf + y * 16;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4];
            for (int x = 0; x < 16; ++x) {
                const int a5 = r[x + 5];
                bo[x] = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
        for (int x = 0; x < 16; ++x) {
            const uint8_t *p = base - 2 * S + x + hx_off;
            int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S];
            const uint8_t *np = p + 5 * S;
            uint8_t *out = dst + x;
            const uint8_t *bp = b_buf + x;
            for (int y = 0; y < 16; ++y) {
                const int a5 = *np; np += S;
                const int h = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                *out = uint8_t((int(*bp) + h + 1) >> 1);
                out += 16; bp += 16;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
        return;
    }

    int16_t tmp[21][16];
    for (int r = 0; r < 21; ++r) {
        const uint8_t *row = base + (r - 2) * S - 2;
        int16_t *tr = tmp[r];
        int a0 = row[0], a1 = row[1], a2 = row[2], a3 = row[3], a4 = row[4];
        for (int x = 0; x < 16; ++x) {
            const int a5 = row[x + 5];
            tr[x] = int16_t(six_tap_comb(a0 + a5, a1 + a4, a2 + a3));
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
    if (fx == 2 && fy != 2) {
        const int yoff = (fy == 3) ? 1 : 0;
        for (int x = 0; x < 16; ++x) {
            int t0 = tmp[0][x], t1 = tmp[1][x], t2 = tmp[2][x], t3 = tmp[3][x], t4 = tmp[4][x];
            uint8_t *out = dst + x;
            for (int y = 0; y < 16; ++y) {
                const int t5 = tmp[y + 5][x];
                const int j = clip_u8((six_tap_comb(t0 + t5, t1 + t4, t2 + t3) + 512) >> 10);
                const int b = clip_u8(((yoff ? t3 : t2) + 16) >> 5);
                *out = uint8_t((b + j + 1) >> 1);
                out += 16;
                t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5;
            }
        }
        return;
    }
    for (int x = 0; x < 16; ++x) {
        int t0 = tmp[0][x], t1 = tmp[1][x], t2 = tmp[2][x], t3 = tmp[3][x], t4 = tmp[4][x];
        uint8_t *out = dst + x;
        for (int y = 0; y < 16; ++y) {
            const int t5 = tmp[y + 5][x];
            *out = clip_u8((six_tap_comb(t0 + t5, t1 + t4, t2 + t3) + 512) >> 10);
            out += 16;
            t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5;
        }
    }
    if (fx != 2) {
        const int hx_off = (fx == 3) ? 1 : 0;
        for (int x = 0; x < 16; ++x) {
            const uint8_t *p = base - 2 * S + x + hx_off;
            int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S];
            const uint8_t *np = p + 5 * S;
            uint8_t *out = dst + x;
            for (int y = 0; y < 16; ++y) {
                const int a5 = *np; np += S;
                const int h = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
                *out = uint8_t((h + int(*out) + 1) >> 1);
                out += 16;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
    }
}

// Exact fused 16x16 qpel SAD with row-level early exit (stops strictly when s >= limit).
inline unsigned sad_16x16_qpel_bounded(const uint8_t *src, const RefView &ref,
                                       int qmv_x, int qmv_y, unsigned limit) {
    const int ix = floor_shift(qmv_x, 2);
    const int iy = floor_shift(qmv_y, 2);
    const unsigned fx = unsigned(qmv_x & 3);
    const unsigned fy = unsigned(qmv_y & 3);
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + iy * S + ix;
    unsigned s = 0;

    if (fx == 0 && fy == 0) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *rr = base + y * S;
            for (int x = 0; x < 16; ++x) {
                const int d = int(sr[x]) - int(rr[x]);
                s += unsigned(magnitude(d));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fy == 0) {
        const int xoff = (fx == 3) ? 1 : 0;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *row = base + y * S;
            for (int x = 0; x < 16; ++x) {
                const int b = clip_u8((six_tap_s(row + x, 1) + 16) >> 5);
                const int p = (fx == 2) ? b : ((int(row[x + xoff]) + b + 1) >> 1);
                const int d = int(sr[x]) - p;
                s += unsigned(magnitude(d));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 0) {
        const int yoff = (fy == 3) ? S : 0;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *row = base + y * S;
            for (int x = 0; x < 16; ++x) {
                const int h = clip_u8((six_tap_s(row + x, S) + 16) >> 5);
                const int p = (fy == 2) ? h : ((int(row[x + yoff]) + h + 1) >> 1);
                const int d = int(sr[x]) - p;
                s += unsigned(magnitude(d));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if ((fx & 1) && (fy & 1)) {
        const int by_off = (fy == 3) ? S : 0;
        const int hx_off = (fx == 3) ? 1 : 0;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *row = base + y * S;
            const uint8_t *brow = row + by_off;
            for (int x = 0; x < 16; ++x) {
                const int b = clip_u8((six_tap_s(brow + x, 1) + 16) >> 5);
                const int h = clip_u8((six_tap_s(row + x + hx_off, S) + 16) >> 5);
                const int d = int(sr[x]) - ((b + h + 1) >> 1);
                s += unsigned(magnitude(d));
            }
            if (s >= limit) return s;
        }
        return s;
    }

    // Lazy 6-row ring buffer for diagonal half-pel j and neighbors (f, q, i, k).
    int16_t ring[8][16];
    auto fill_h = [&](int ry) {
        const uint8_t *row = base + ry * S;
        int16_t *dst = ring[(ry + 2) & 7];
        for (int x = 0; x < 16; ++x) dst[x] = int16_t(six_tap_s(row + x, 1));
    };
    for (int ry = -2; ry <= 2; ++ry) fill_h(ry);
    const int hx_off = (fx == 3) ? 1 : 0;
    for (int y = 0; y < 16; ++y) {
        fill_h(y + 3);
        const int16_t *r0 = ring[(y + 0) & 7];
        const int16_t *r1 = ring[(y + 1) & 7];
        const int16_t *r2 = ring[(y + 2) & 7];
        const int16_t *r3 = ring[(y + 3) & 7];
        const int16_t *r4 = ring[(y + 4) & 7];
        const int16_t *r5 = ring[(y + 5) & 7];
        const uint8_t *sr = src + y * 16;
        const uint8_t *vrow = base + y * S + hx_off;
        for (int x = 0; x < 16; ++x) {
            const int jsum = (int(r2[x]) + int(r3[x])) * 20
                           - (int(r1[x]) + int(r4[x])) * 5
                           + (int(r0[x]) + int(r5[x]));
            const int j = clip_u8((jsum + 512) >> 10);
            int p;
            if (fx == 2 && fy == 2) {
                p = j;
            } else if (fx == 2) {
                const int b = clip_u8((int((fy == 3 ? r3 : r2)[x]) + 16) >> 5);
                p = (b + j + 1) >> 1;
            } else {
                const int h = clip_u8((six_tap_s(vrow + x, S) + 16) >> 5);
                p = (h + j + 1) >> 1;
            }
            const int d = int(sr[x]) - p;
            s += unsigned(magnitude(d));
        }
        if (s >= limit) return s;
    }
    return s;
}

__attribute__((noinline, optimize("O2")))
inline void inter_predict_chroma(uint8_t *dst, const uint8_t *plane, int stride,
                                 int qmv_x, int qmv_y) {
    const int cx = floor_shift(qmv_x, 3);
    const int cy = floor_shift(qmv_y, 3);
    const unsigned fx = unsigned(qmv_x & 7);
    const unsigned fy = unsigned(qmv_y & 7);
    const uint8_t *base = plane + cy * stride + cx;
    if (fx == 0 && fy == 0) {
        for (int iy = 0; iy < 8; ++iy)
            __builtin_memcpy(dst + iy * 8, base + iy * stride, 8);
        return;
    }
    if (fy == 0) {
        if (fx == 4) {
            for (int iy = 0; iy < 8; ++iy) {
                const uint8_t *r0 = base + iy * stride;
                uint8_t *out = dst + iy * 8;
                int a0 = r0[0];
                for (int ix = 0; ix < 8; ++ix) {
                    const int a1 = r0[ix + 1];
                    out[ix] = uint8_t((a0 + a1 + 1) >> 1);
                    a0 = a1;
                }
            }
            return;
        }
        const int fxi = int(fx);
        for (int iy = 0; iy < 8; ++iy) {
            const uint8_t *r0 = base + iy * stride;
            uint8_t *out = dst + iy * 8;
            int a0 = r0[0];
            for (int ix = 0; ix < 8; ++ix) {
                const int a1 = r0[ix + 1];
                out[ix] = uint8_t(((a0 << 3) + fxi * (a1 - a0) + 4) >> 3);
                a0 = a1;
            }
        }
        return;
    }
    if (fx == 0) {
        if (fy == 4) {
            for (int ix = 0; ix < 8; ++ix) {
                const uint8_t *p = base + ix;
                uint8_t *out = dst + ix;
                int a0 = *p;
                for (int iy = 0; iy < 8; ++iy) {
                    p += stride;
                    const int a1 = *p;
                    *out = uint8_t((a0 + a1 + 1) >> 1);
                    out += 8;
                    a0 = a1;
                }
            }
            return;
        }
        const int fyi = int(fy);
        for (int ix = 0; ix < 8; ++ix) {
            const uint8_t *p = base + ix;
            uint8_t *out = dst + ix;
            int a0 = *p;
            for (int iy = 0; iy < 8; ++iy) {
                p += stride;
                const int a1 = *p;
                *out = uint8_t(((a0 << 3) + fyi * (a1 - a0) + 4) >> 3);
                out += 8;
                a0 = a1;
            }
        }
        return;
    }
    const int fxi = int(fx), fyi = int(fy);
    for (int iy = 0; iy < 8; ++iy) {
        const uint8_t *r0 = base + iy * stride;
        const uint8_t *r1 = r0 + stride;
        uint8_t *out = dst + iy * 8;
        int t0 = (int(r0[0]) << 3) + fyi * (int(r1[0]) - int(r0[0]));
        for (int ix = 0; ix < 8; ++ix) {
            const int t1 = (int(r0[ix + 1]) << 3) + fyi * (int(r1[ix + 1]) - int(r0[ix + 1]));
            out[ix] = uint8_t(((t0 << 3) + fxi * (t1 - t0) + 32) >> 6);
            t0 = t1;
        }
    }
}

inline void inter_predict(uint8_t *dst, const RefView &ref, int qmv_x, int qmv_y) {
    inter_predict_luma_qpel(dst, ref, qmv_x, qmv_y);
    inter_predict_chroma(dst + 256, ref.u, ref.uv_stride, qmv_x, qmv_y);
    inter_predict_chroma(dst + 320, ref.v, ref.uv_stride, qmv_x, qmv_y);
}
inline void inter_predict(uint8_t *dst, const RefWindow &ref, int qmv_x, int qmv_y) {
    inter_predict(dst, make_ref_view(ref), qmv_x, qmv_y);
}

// ITU-T H.264 clause 8.4.1.3.1 motion vector predictor for 16x16 / 16x8 / 8x16 and P_Skip.
inline void predict_mvp_generic(bool ha, bool ia, int ax, int ay,
                                bool hb, bool ib, int bx, int by,
                                bool hc, bool ic, int cx, int cy,
                                int &mvp_x, int &mvp_y) {
    if (!hb && !hc) {
        mvp_x = ax; mvp_y = ay;
    } else if (int(ia) + int(ib) + int(ic) == 1) {
        if (ia) { mvp_x = ax; mvp_y = ay; }
        else if (ib) { mvp_x = bx; mvp_y = by; }
        else { mvp_x = cx; mvp_y = cy; }
    } else {
        mvp_x = median3(ax, bx, cx);
        mvp_y = median3(ay, by, cy);
    }
}

inline void predict_mvp(const MotionInfo *a, const MotionInfo *b,
                        const MotionInfo *c, const MotionInfo *d,
                        int &mvp_x, int &mvp_y, int &skip_x, int &skip_y) {
    const bool ha = a != nullptr;
    const bool hb = b != nullptr;
    const MotionInfo *ce = c ? c : d;
    const bool hc = ce != nullptr;
    const unsigned cq = c ? 2u : 3u;

    const bool ia = ha && a->is_inter;
    const bool ib = hb && b->is_inter;
    const bool ic = hc && ce->is_inter;
    const int ax = ia ? a->mv_x[1] : 0, ay = ia ? a->mv_y[1] : 0;
    const int bx = ib ? b->mv_x[2] : 0, by = ib ? b->mv_y[2] : 0;
    const int cx = ic ? ce->mv_x[cq] : 0, cy = ic ? ce->mv_y[cq] : 0;

    predict_mvp_generic(ha, ia, ax, ay, hb, ib, bx, by, hc, ic, cx, cy, mvp_x, mvp_y);

    const bool zero_a = ia && ax == 0 && ay == 0;
    const bool zero_b = ib && bx == 0 && by == 0;
    if (!ha || !hb || zero_a || zero_b) {
        skip_x = 0; skip_y = 0;
    } else {
        skip_x = mvp_x; skip_y = mvp_y;
    }
}

inline void predict_mvp_16x8(const MotionInfo *a, const MotionInfo *b,
                             const MotionInfo *c, const MotionInfo *d,
                             unsigned part, int p0_x, int p0_y,
                             int &mvp_x, int &mvp_y) {
    if (part == 0) {
        if (b && b->is_inter) { mvp_x = b->mv_x[2]; mvp_y = b->mv_y[2]; return; }
        const MotionInfo *ce = c ? c : d;
        const unsigned cq = c ? 2u : 3u;
        const bool ia = a && a->is_inter, ic = ce && ce->is_inter;
        predict_mvp_generic(a != nullptr, ia, ia ? a->mv_x[1] : 0, ia ? a->mv_y[1] : 0,
                            b != nullptr, false, 0, 0,
                            ce != nullptr, ic, ic ? ce->mv_x[cq] : 0, ic ? ce->mv_y[cq] : 0,
                            mvp_x, mvp_y);
    } else {
        if (a && a->is_inter) { mvp_x = a->mv_x[3]; mvp_y = a->mv_y[3]; return; }
        // C is unavailable for bottom 16x8, substituted with D = top-right of left MB (a quad 1).
        const bool id = a && a->is_inter;
        predict_mvp_generic(a != nullptr, false, 0, 0,
                            true, true, p0_x, p0_y,
                            a != nullptr, id, id ? a->mv_x[1] : 0, id ? a->mv_y[1] : 0,
                            mvp_x, mvp_y);
    }
}

inline void predict_mvp_8x16(const MotionInfo *a, const MotionInfo *b,
                             const MotionInfo *c, const MotionInfo *d,
                             unsigned part, int p0_x, int p0_y,
                             int &mvp_x, int &mvp_y) {
    if (part == 0) {
        if (a && a->is_inter) { mvp_x = a->mv_x[1]; mvp_y = a->mv_y[1]; return; }
        // C for left 8x16 is above-right 8x8 inside above MB (b quad 3), D is d quad 3.
        const MotionInfo *ce = b ? b : d;
        const bool ib = b && b->is_inter, ic = ce && ce->is_inter;
        predict_mvp_generic(a != nullptr, false, 0, 0,
                            b != nullptr, ib, ib ? b->mv_x[2] : 0, ib ? b->mv_y[2] : 0,
                            ce != nullptr, ic, ic ? ce->mv_x[3] : 0, ic ? ce->mv_y[3] : 0,
                            mvp_x, mvp_y);
    } else {
        // C for right 8x16 is c quad 2; if c unavailable, substituted with D = b quad 2.
        const MotionInfo *ce = c ? c : b;
        if (ce && ce->is_inter) { mvp_x = ce->mv_x[2]; mvp_y = ce->mv_y[2]; return; }
        const bool ib = b && b->is_inter;
        predict_mvp_generic(true, true, p0_x, p0_y,
                            b != nullptr, ib, ib ? b->mv_x[3] : 0, ib ? b->mv_y[3] : 0,
                            ce != nullptr, false, 0, 0,
                            mvp_x, mvp_y);
    }
}

__attribute__((noinline, optimize("Os")))
inline void inter_predict_luma_rect(uint8_t *dst, int dst_stride, const RefView &ref,
                                    int ox, int oy, int rw, int rh, int qmv_x, int qmv_y) {
    const int S = ref.y_stride;
    const int ix = floor_shift(qmv_x, 2);
    const int iy = floor_shift(qmv_y, 2);
    const unsigned fx = unsigned(qmv_x & 3);
    const unsigned fy = unsigned(qmv_y & 3);
    const uint8_t *base = ref.y + (oy + iy) * S + (ox + ix);

    if (fx == 0 && fy == 0) {
        for (int y = 0; y < rh; ++y)
            for (int x = 0; x < rw; ++x)
                dst[y * dst_stride + x] = base[y * S + x];
        return;
    }
    if (fy == 0) {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *row = base + y * S;
            for (int x = 0; x < rw; ++x) {
                const uint8_t h = clip_u8((six_tap_s(row + x, 1) + 16) >> 5);
                if (fx == 2) dst[y * dst_stride + x] = h;
                else dst[y * dst_stride + x] = uint8_t((int(row[x + (fx == 3 ? 1 : 0)]) + int(h) + 1) >> 1);
            }
        }
        return;
    }
    if (fx == 0) {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *row = base + y * S;
            for (int x = 0; x < rw; ++x) {
                const uint8_t v = clip_u8((six_tap_s(row + x, S) + 16) >> 5);
                if (fy == 2) dst[y * dst_stride + x] = v;
                else dst[y * dst_stride + x] = uint8_t((int(row[x + (fy == 3 ? S : 0)]) + int(v) + 1) >> 1);
            }
        }
        return;
    }
    if (fx != 2 && fy != 2) {
        const int hr_off = fy == 3 ? 1 : 0;
        const int vc_off = fx == 3 ? 1 : 0;
        for (int y = 0; y < rh; ++y) {
            const uint8_t *hrow = base + (y + hr_off) * S;
            const uint8_t *vrow = base + y * S;
            for (int x = 0; x < rw; ++x) {
                const uint8_t h = clip_u8((six_tap_s(hrow + x, 1) + 16) >> 5);
                const uint8_t v = clip_u8((six_tap_s(vrow + x + vc_off, S) + 16) >> 5);
                dst[y * dst_stride + x] = uint8_t((int(h) + int(v) + 1) >> 1);
            }
        }
        return;
    }
    int16_t tmp[21][16];
    for (int ry = -2; ry < rh + 3; ++ry) {
        const uint8_t *row = base + ry * S;
        for (int x = 0; x < rw; ++x)
            tmp[ry + 2][x] = int16_t(six_tap_s(row + x, 1));
    }
    for (int y = 0; y < rh; ++y) {
        for (int x = 0; x < rw; ++x) {
            const int jsum = (int(tmp[y + 2][x]) + int(tmp[y + 3][x])) * 20
                           - (int(tmp[y + 1][x]) + int(tmp[y + 4][x])) * 5
                           + (int(tmp[y + 0][x]) + int(tmp[y + 5][x]));
            const uint8_t j = clip_u8((jsum + 512) >> 10);
            if (fx == 2 && fy == 2) {
                dst[y * dst_stride + x] = j;
            } else if (fx == 2) {
                const uint8_t h = clip_u8((int(tmp[y + 2 + (fy == 3 ? 1 : 0)][x]) + 16) >> 5);
                dst[y * dst_stride + x] = uint8_t((int(h) + int(j) + 1) >> 1);
            } else {
                const uint8_t v = clip_u8((six_tap_s(base + y * S + x + (fx == 3 ? 1 : 0), S) + 16) >> 5);
                dst[y * dst_stride + x] = uint8_t((int(v) + int(j) + 1) >> 1);
            }
        }
    }
}

__attribute__((noinline, optimize("Os")))
inline void inter_predict_chroma_rect(uint8_t *dst, int dst_stride, const uint8_t *ref_c, int S,
                                      int ox, int oy, int rw, int rh, int qmv_x, int qmv_y) {
    const int ix = floor_shift(qmv_x, 3);
    const int iy = floor_shift(qmv_y, 3);
    const int dx = qmv_x & 7;
    const int dy = qmv_y & 7;
    const int w00 = (8 - dx) * (8 - dy);
    const int w01 = dx * (8 - dy);
    const int w10 = (8 - dx) * dy;
    const int w11 = dx * dy;
    const uint8_t *base = ref_c + (oy + iy) * S + (ox + ix);
    for (int y = 0; y < rh; ++y) {
        const uint8_t *r0 = base + y * S;
        const uint8_t *r1 = r0 + S;
        for (int x = 0; x < rw; ++x) {
            const int v = w00 * int(r0[x]) + w01 * int(r0[x + 1]) +
                          w10 * int(r1[x]) + w11 * int(r1[x + 1]);
            dst[y * dst_stride + x] = uint8_t((v + 32) >> 6);
        }
    }
}

struct ScalarMath {
    unsigned sad(const uint8_t *src, const uint8_t *pred, unsigned n) {
        unsigned sum = 0;
        for (unsigned i = 0; i < n; ++i)
            sum += unsigned(magnitude(int(src[i]) - int(pred[i])));
        return sum;
    }

    unsigned sse(const uint8_t *src, const uint8_t *recon, unsigned n) {
        unsigned sum = 0;
        for (unsigned i = 0; i < n; ++i) {
            const int d = int(src[i]) - int(recon[i]);
            sum += unsigned(d * d);
        }
        return sum;
    }

    void transform(int blocks[24][16], const uint8_t *src, const uint8_t *pred) {
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned span = p ? 8 : 16, offset = pixel_offset(p);
            for (unsigned y = 0; y < span; ++y) {
                for (unsigned x = 0; x < span; ++x) {
                    const unsigned b = block_offset(p) + (y / 4) * (span / 4) + x / 4;
                    const unsigned i = offset + y * span + x;
                    blocks[b][4 * (y % 4) + x % 4] = int(src[i]) - int(pred[i]);
                }
            }
        }
        for (unsigned b = 0; b < 24; ++b)
            separable(blocks[b], 4, forward_line<int>);
    }

    void scale_ac(Record &out, int blocks[24][16], int luma_qp, int uv_qp) {
        for (unsigned b = 0; b < 24; ++b) {
            if (true && b < 16) {
                rdoq_block_luma(out.ac[b], blocks[b], out.nz[b], 1, luma_qp, 341u);
                continue;
            }
            const int qp = b < 16 ? luma_qp : uv_qp;
            const int power = 1 << (qp / 6);
            out.ac[b][0] = 0;
            out.nz[b] = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const unsigned pos = coefficient_class(i);
                const int level = quantize(blocks[b][i], multiplier[qp % 6][pos], 15 + qp / 6);
                out.ac[b][i] = int16_t(level);
                out.nz[b] += level != 0;
                blocks[b][i] = level * inverse_multiplier[qp % 6][pos] * power;
            }
        }
    }

    void scale_inter(Record &out, int blocks[24][16], int luma_qp, int uv_qp) {
        for (unsigned b = 0; b < 24; ++b) {
            if (b < 16) {
                rdoq_block_luma(out.ac[b], blocks[b], out.nz[b], 0, luma_qp, 256u);
                continue;
            }
            const int power = 1 << (uv_qp / 6);
            out.ac[b][0] = 0;
            out.nz[b] = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const unsigned pos = coefficient_class(i);
                const int level = quantize_chroma_inter(blocks[b][i], multiplier[uv_qp % 6][pos], 15 + uv_qp / 6);
                out.ac[b][i] = int16_t(level);
                out.nz[b] += level != 0;
                blocks[b][i] = level * inverse_multiplier[uv_qp % 6][pos] * power;
            }
        }
    }

    void reconstruct(uint8_t *dst, int blocks[24][16], const uint8_t *pred,
                     const Record * = nullptr, bool = false) {
        for (unsigned b = 0; b < 24; ++b)
            separable(blocks[b], 4, [](const int *x, int *y) {
                inverse_line(x, y, [](int v) { return floor_shift(v, 1); });
            });
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned span = p ? 8 : 16, offset = pixel_offset(p);
            for (unsigned y = 0; y < span; ++y) {
                for (unsigned x = 0; x < span; ++x) {
                    const unsigned b = block_offset(p) + (y / 4) * (span / 4) + x / 4;
                    const unsigned i = offset + y * span + x;
                    const int delta = round_shift(blocks[b][4 * (y % 4) + x % 4], 6);
                    dst[i] = uint8_t(minimum(255, maximum(0, int(pred[i]) + delta)));
                }
            }
        }
    }
};

struct HalfPelCache {
    int16_t hraw[22][17];
    uint8_t H[18][17];
    uint8_t V[17][18];
    uint8_t J[17][17];
};

struct Pixels {
    uint8_t source[384], prediction[384], candidate[384];
    int blocks[24][16];
    HalfPelCache hcache;
};

inline void store_edges(Record &out) {
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned span = p ? 8 : 16, off = pixel_offset(p), edge = edge_offset(p);
        for (unsigned i = 0; i < span; ++i) {
            out.edge.bottom[edge + i] = out.pixels[off + (span - 1) * span + i];
            out.edge.right[edge + i] = out.pixels[off + i * span + span - 1];
        }
    }
}

inline unsigned cabac_mvd_bits(int v) {
    const unsigned a = unsigned(magnitude(v));
    if (a == 0) return 1u;
    if (a < 9u) return a + 2u;
    return 10u + 2u * (31u - unsigned(__builtin_clz(a - 9u + 8u)));
}

inline unsigned coeff_bit_estimate(const int16_t *c, unsigned start, unsigned end) {
    unsigned nz = 0, lv_bits = 0, last_pos = 0;
    if (end == 4) {
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned a = unsigned(magnitude(c[i]));
            if (a) {
                ++nz; last_pos = i;
                lv_bits += (a == 1u) ? 2u : (a < 15u ? a + 1u : 16u);
            }
        }
    } else {
        for (unsigned zz = start; zz < end; ++zz) {
            const unsigned a = unsigned(magnitude(c[h264_zigzag[zz]]));
            if (a) {
                ++nz; last_pos = zz - start;
                lv_bits += (a == 1u) ? 2u : (a < 15u ? a + 1u : 16u);
            }
        }
    }
    if (!nz) return 1u;
    // cbf(2) + sig_map(~(last_pos+1)/2 + nz) + last_flags(nz) + levels+signs
    return 2u + ((last_pos + 2u) >> 1) + nz + lv_bits;
}

inline unsigned coeff_bit_estimate_nz(const int16_t *c, unsigned start, unsigned target_nz) {
    if (!target_nz) return 1u;
    unsigned nz = 0, lv_bits = 0, last_pos = 0;
    for (unsigned zz = start; zz < 16u; ++zz) {
        const unsigned a = unsigned(magnitude(c[h264_zigzag[zz]]));
        if (a) {
            ++nz; last_pos = zz - start;
            lv_bits += (a == 1u) ? 2u : (a < 15u ? a + 1u : 16u);
            if (nz == target_nz) break;
        }
    }
    return 2u + ((last_pos + 2u) >> 1) + nz + lv_bits;
}

inline unsigned estimate_bits(const Record &m, bool is_p) {
    if (m.mb_kind == mb_pskip)
        return 1;
    unsigned bits = 0;
    if (m.mb_kind == mb_p16 || m.mb_kind == mb_p16x8 || m.mb_kind == mb_p8x16) {
        bits += (m.mb_kind == mb_p16) ? 2u : 4u;
        bits += cabac_mvd_bits(m.mvd_x) + cabac_mvd_bits(m.mvd_y);
        if (m.mb_kind != mb_p16)
            bits += cabac_mvd_bits(m.mvd2_x) + cabac_mvd_bits(m.mvd2_y);
        const unsigned cbp = unsigned(m.luma_cbp) + 16u * unsigned(m.chroma_cbp);
        bits += cbp == 0 ? 3u : 5u;
        if (cbp) {
            bits += 1;
            for (unsigned q = 0; q < 4; ++q) {
                if ((m.luma_cbp >> q) & 1) {
                    const unsigned qx = (q & 1) * 2, qy = (q >> 1) * 2;
                    for (unsigned sb = 0; sb < 4; ++sb) {
                        const unsigned b = 4 * (qy + (sb >> 1)) + qx + (sb & 1);
                        bits += coeff_bit_estimate_nz(m.ac[b], 0, m.nz[b]);
                    }
                }
            }
            if (m.chroma_cbp) {
                bits += coeff_bit_estimate(m.dc[1], 0, 4);
                bits += coeff_bit_estimate(m.dc[2], 0, 4);
            }
            if (m.chroma_cbp == 2) {
                for (unsigned b = 16; b < 24; ++b)
                    bits += coeff_bit_estimate_nz(m.ac[b], 1, m.nz[b]);
            }
        }
        return bits;
    }
    bits += is_p ? 9u : 6u;
    bits += (m.chroma_mode == 0) ? 1u : (m.chroma_mode + 1u);
    bits += coeff_bit_estimate(m.dc[0], 0, 16);
    if (m.luma_cbp) {
        for (unsigned b = 0; b < 16; ++b)
            bits += coeff_bit_estimate_nz(m.ac[b], 1, m.nz[b]);
    }
    if (m.chroma_cbp) {
        bits += coeff_bit_estimate(m.dc[1], 0, 4);
        bits += coeff_bit_estimate(m.dc[2], 0, 4);
    }
    if (m.chroma_cbp == 2) {
        for (unsigned b = 16; b < 24; ++b)
            bits += coeff_bit_estimate_nz(m.ac[b], 1, m.nz[b]);
    }
    return bits;
}

// Fast branchless 4x-unrolled integer-pel 16x16 SAD with row-level early exit.
__attribute__((noinline, optimize("O2")))
inline unsigned sad_16x16_int_bounded(const uint8_t *src, const RefView &ref,
                                      int ix, int iy, unsigned limit) {
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + iy * S + ix;
    unsigned s = 0;
    for (int y = 0; y < 16; ++y) {
        const uint8_t *sr = src + y * 16;
        const uint8_t *rr = base + y * S;
        s += abs_diff_u8(sr[0], rr[0]) + abs_diff_u8(sr[1], rr[1]) +
             abs_diff_u8(sr[2], rr[2]) + abs_diff_u8(sr[3], rr[3]) +
             abs_diff_u8(sr[4], rr[4]) + abs_diff_u8(sr[5], rr[5]) +
             abs_diff_u8(sr[6], rr[6]) + abs_diff_u8(sr[7], rr[7]) +
             abs_diff_u8(sr[8], rr[8]) + abs_diff_u8(sr[9], rr[9]) +
             abs_diff_u8(sr[10], rr[10]) + abs_diff_u8(sr[11], rr[11]) +
             abs_diff_u8(sr[12], rr[12]) + abs_diff_u8(sr[13], rr[13]) +
             abs_diff_u8(sr[14], rr[14]) + abs_diff_u8(sr[15], rr[15]);
        if (s >= limit) return s;
    }
    return s;
}

// Fast branchless 4x-unrolled bilinear 16x16 SAD for subpel candidate screening (zero 6-taps!).
inline unsigned sad_16x16_bilin_fast(const uint8_t *src, const RefView &ref,
                                     int qx, int qy, unsigned limit) {
    const int S = ref.y_stride;
    const int ix = floor_shift(qx, 2), iy = floor_shift(qy, 2);
    const int fx = qx & 3, fy = qy & 3;
    const uint8_t *base = ref.y + iy * S + ix;
    unsigned s = 0;
    if (fy == 0) {
        if (fx == 0) return sad_16x16_int_bounded(src, ref, ix, iy, limit);
        if (fx == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *sr = src + y * 16, *rr = base + y * S;
                for (int x = 0; x < 16; x += 4) {
                    s += abs_diff_u8(sr[x + 0], (int(rr[x + 0]) + int(rr[x + 1]) + 1) >> 1) +
                         abs_diff_u8(sr[x + 1], (int(rr[x + 1]) + int(rr[x + 2]) + 1) >> 1) +
                         abs_diff_u8(sr[x + 2], (int(rr[x + 2]) + int(rr[x + 3]) + 1) >> 1) +
                         abs_diff_u8(sr[x + 3], (int(rr[x + 3]) + int(rr[x + 4]) + 1) >> 1);
                }
                if (s >= limit) return s;
            }
        } else {
            const int w1 = fx, w0 = 4 - fx;
            for (int y = 0; y < 16; ++y) {
                const uint8_t *sr = src + y * 16, *rr = base + y * S;
                for (int x = 0; x < 16; x += 4) {
                    s += abs_diff_u8(sr[x + 0], (w0 * int(rr[x + 0]) + w1 * int(rr[x + 1]) + 2) >> 2) +
                         abs_diff_u8(sr[x + 1], (w0 * int(rr[x + 1]) + w1 * int(rr[x + 2]) + 2) >> 2) +
                         abs_diff_u8(sr[x + 2], (w0 * int(rr[x + 2]) + w1 * int(rr[x + 3]) + 2) >> 2) +
                         abs_diff_u8(sr[x + 3], (w0 * int(rr[x + 3]) + w1 * int(rr[x + 4]) + 2) >> 2);
                }
                if (s >= limit) return s;
            }
        }
        return s;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
                for (int x = 0; x < 16; x += 4) {
                    s += abs_diff_u8(sr[x + 0], (int(r0[x + 0]) + int(r1[x + 0]) + 1) >> 1) +
                         abs_diff_u8(sr[x + 1], (int(r0[x + 1]) + int(r1[x + 1]) + 1) >> 1) +
                         abs_diff_u8(sr[x + 2], (int(r0[x + 2]) + int(r1[x + 2]) + 1) >> 1) +
                         abs_diff_u8(sr[x + 3], (int(r0[x + 3]) + int(r1[x + 3]) + 1) >> 1);
                }
                if (s >= limit) return s;
            }
        } else {
            const int w1 = fy, w0 = 4 - fy;
            for (int y = 0; y < 16; ++y) {
                const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
                for (int x = 0; x < 16; x += 4) {
                    s += abs_diff_u8(sr[x + 0], (w0 * int(r0[x + 0]) + w1 * int(r1[x + 0]) + 2) >> 2) +
                         abs_diff_u8(sr[x + 1], (w0 * int(r0[x + 1]) + w1 * int(r1[x + 1]) + 2) >> 2) +
                         abs_diff_u8(sr[x + 2], (w0 * int(r0[x + 2]) + w1 * int(r1[x + 2]) + 2) >> 2) +
                         abs_diff_u8(sr[x + 3], (w0 * int(r0[x + 3]) + w1 * int(r1[x + 3]) + 2) >> 2);
                }
                if (s >= limit) return s;
            }
        }
        return s;
    }
    if (fx == 2 && fy == 2) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
            for (int x = 0; x < 16; x += 4) {
                s += abs_diff_u8(sr[x + 0], (int(r0[x + 0]) + int(r0[x + 1]) + int(r1[x + 0]) + int(r1[x + 1]) + 2) >> 2) +
                     abs_diff_u8(sr[x + 1], (int(r0[x + 1]) + int(r0[x + 2]) + int(r1[x + 1]) + int(r1[x + 2]) + 2) >> 2) +
                     abs_diff_u8(sr[x + 2], (int(r0[x + 2]) + int(r0[x + 3]) + int(r1[x + 2]) + int(r1[x + 3]) + 2) >> 2) +
                     abs_diff_u8(sr[x + 3], (int(r0[x + 3]) + int(r0[x + 4]) + int(r1[x + 3]) + int(r1[x + 4]) + 2) >> 2);
            }
            if (s >= limit) return s;
        }
        return s;
    }
    const int wx1 = fx, wx0 = 4 - fx, wy1 = fy, wy0 = 4 - fy;
    const int w00 = wx0 * wy0, w01 = wx1 * wy0, w10 = wx0 * wy1, w11 = wx1 * wy1;
    for (int y = 0; y < 16; ++y) {
        const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
        for (int x = 0; x < 16; x += 4) {
            s += abs_diff_u8(sr[x + 0], (w00 * int(r0[x + 0]) + w01 * int(r0[x + 1]) + w10 * int(r1[x + 0]) + w11 * int(r1[x + 1]) + 8) >> 4) +
                 abs_diff_u8(sr[x + 1], (w00 * int(r0[x + 1]) + w01 * int(r0[x + 2]) + w10 * int(r1[x + 1]) + w11 * int(r1[x + 2]) + 8) >> 4) +
                 abs_diff_u8(sr[x + 2], (w00 * int(r0[x + 2]) + w01 * int(r0[x + 3]) + w10 * int(r1[x + 2]) + w11 * int(r1[x + 3]) + 8) >> 4) +
                 abs_diff_u8(sr[x + 3], (w00 * int(r0[x + 3]) + w01 * int(r0[x + 4]) + w10 * int(r1[x + 3]) + w11 * int(r1[x + 4]) + 8) >> 4);
        }
        if (s >= limit) return s;
    }
    return s;
}

#ifdef H264ENC_SLICE_I
#define H264_I_OPT optimize("O2")
#else
#define H264_I_OPT optimize("Os")
#endif

template<class Math>
__attribute__((noinline, H264_I_OPT))
inline Mode decide(Pixels &w, unsigned first, unsigned last, const Edges *above,
                   const Edges *left, Math &, unsigned *out_best_sad = nullptr,
                   const uint8_t *tl = nullptr) {
    unsigned best = 0xffffffffu;
    Mode winner = dc;
    for (unsigned i = dc; i <= plane; ++i) {
        const Mode mode = Mode(i);
        if ((mode == horizontal && !left) || (mode == vertical && !above) ||
            (mode == plane && (!above || !left || !tl)))
            continue;
        const unsigned start = pixel_offset(first);
        const unsigned end = last == 3 ? 384 : pixel_offset(last);
        for (unsigned p = first; p < last; ++p) {
            const unsigned offset = pixel_offset(p), edge = edge_offset(p), span = p ? 8 : 16;
            predict(w.candidate + offset, span, mode, above ? above->bottom + edge : nullptr,
                    left ? left->right + edge : nullptr, tl ? int(tl[p]) : -1);
        }
        unsigned cost = 0;
        for (unsigned p = first; p < last; ++p) {
            const unsigned offset = pixel_offset(p), span = p ? 8 : 16;
            cost += satd_rect(w.source + offset, int(span), w.candidate + offset, int(span), span, span);
        }
        if (cost < best) {
            best = cost;
            winner = mode;
            for (unsigned j = start; j < end; ++j)
                w.prediction[j] = w.candidate[j];
        }
    }
    if (out_best_sad) *out_best_sad = best;
    return winner;
}

template<class Math>
__attribute__((noinline, H264_I_OPT))
inline void analyze_i16(Pixels &w, Record &out, const Edges *above, const Edges *left,
                        int qp, Math &math, const uint8_t *tl = nullptr) {
    out.mb_kind = mb_i16;
    out.motion = make_motion_uniform(0, 0, 0);
    out.mvd_x = out.mvd_y = out.mvd2_x = out.mvd2_y = 0;
    const Mode lm = decide(w, 0, 1, above, left, math, nullptr, tl);
    out.luma_mode = uint8_t(lm == plane ? 3u : 2u - unsigned(lm));
    out.chroma_mode = uint8_t(decide(w, 1, 3, above, left, math, nullptr, tl));
    math.transform(w.blocks, w.source, w.prediction);
    const int uv_qp = chroma_qp(qp);
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned span = p ? 2 : 4, offset = block_offset(p);
        const int q = p ? uv_qp : qp;
        const int inv = inverse_multiplier[q % 6][0] * (1 << (q / 6));
        int values[16];
        for (unsigned i = 0; i < span * span; ++i)
            values[i] = w.blocks[offset + i][0];
        hadamard(values, span);
        for (unsigned i = 0; i < span * span; ++i) {
            const int v = p ? values[i] : round_shift(values[i], 1);
            values[i] = out.dc[p][i] = int16_t(quantize(v, multiplier[q % 6][0], 16 + q / 6));
        }
        hadamard(values, span);
        for (unsigned i = 0; i < span * span; ++i)
            w.blocks[offset + i][0] = p ? floor_shift(values[i] * inv, 1)
                                        : round_shift(values[i] * inv, 2);
    }
    math.scale_ac(out, w.blocks, qp, uv_qp);
    out.luma_cbp = 0;
    out.chroma_cbp = 0;
    for (unsigned i = 0; i < 16; ++i)
        out.luma_cbp |= out.nz[i] != 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (out.dc[p][i] && !out.chroma_cbp) out.chroma_cbp = 1;
            if (out.nz[block_offset(p) + i]) out.chroma_cbp = 2;
        }
    }
    math.reconstruct(out.pixels, w.blocks, w.prediction, &out, false);
    store_edges(out);
}

template<class Math>
__attribute__((noinline, optimize("O2")))
inline void finish_inter_from_pred(Pixels &w, Record &out, int qp, Math &math) {
    math.transform(w.blocks, w.source, w.prediction);
    const int uv_qp = chroma_qp(qp);
    for (unsigned p = 1; p < 3; ++p) {
        const unsigned offset = block_offset(p);
        const int inv = inverse_multiplier[uv_qp % 6][0] * (1 << (uv_qp / 6));
        int values[4];
        for (unsigned i = 0; i < 4; ++i)
            values[i] = w.blocks[offset + i][0];
        hadamard(values, 2);
        for (unsigned i = 0; i < 4; ++i)
            values[i] = out.dc[p][i] = int16_t(quantize_chroma_inter(values[i], multiplier[uv_qp % 6][0], 16 + uv_qp / 6));
        hadamard(values, 2);
        for (unsigned i = 0; i < 4; ++i)
            w.blocks[offset + i][0] = floor_shift(values[i] * inv, 1);
    }
    math.scale_inter(out, w.blocks, qp, uv_qp);
    // Luma-only 8x8 quadrant decimation (threshold < 4)
    out.luma_cbp = 0;
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned qx = (q & 1u) * 2u, qy = (q >> 1u) * 2u;
        unsigned qscore = 0;
        bool any_nz = false;
        for (unsigned sb = 0; sb < 4; ++sb) {
            const unsigned b = 4u * (qy + (sb >> 1u)) + qx + (sb & 1u);
            if (out.nz[b]) {
                any_nz = true;
                qscore += decimate_score_block(out.ac[b], 0);
                if (qscore >= 4u) break;
            }
        }
        if (any_nz && qscore < 4u) {
            for (unsigned sb = 0; sb < 4; ++sb) {
                const unsigned b = 4u * (qy + (sb >> 1u)) + qx + (sb & 1u);
                if (out.nz[b]) {
                    for (unsigned i = 0; i < 16; ++i) { out.ac[b][i] = 0; w.blocks[b][i] = 0; }
                    out.nz[b] = 0;
                }
            }
        } else if (any_nz) {
            out.luma_cbp |= uint8_t(1u << q);
        }
    }
    out.chroma_cbp = 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (out.dc[p][i] && !out.chroma_cbp) out.chroma_cbp = 1;
            if (out.nz[block_offset(p) + i]) out.chroma_cbp = 2;
        }
    }
    if (out.luma_cbp == 0 && out.chroma_cbp == 0) {
        __builtin_memcpy(out.pixels, w.prediction, 384);
    } else {
        math.reconstruct(out.pixels, w.blocks, w.prediction, &out, true);
    }
}

template<class Math>
inline void encode_inter_candidate(Pixels &w, Record &out, const RefView &ref,
                                   int qmv_x, int qmv_y, int mvp_x, int mvp_y,
                                   int qp, Math &math, bool luma_precomputed = false) {
    out.mb_kind = mb_p16;
    out.motion = make_motion_uniform(qmv_x, qmv_y, 1);
    out.mvd_x = int16_t(qmv_x - mvp_x);
    out.mvd_y = int16_t(qmv_y - mvp_y);
    out.mvd2_x = out.mvd2_y = 0;
    out.luma_mode = 0;
    out.chroma_mode = 0;
    if (!luma_precomputed)
        inter_predict_luma_qpel(w.prediction, ref, qmv_x, qmv_y);
    inter_predict_chroma(w.prediction + 256, ref.u, ref.uv_stride, qmv_x, qmv_y);
    inter_predict_chroma(w.prediction + 320, ref.v, ref.uv_stride, qmv_x, qmv_y);
    finish_inter_from_pred(w, out, qp, math);
}

__attribute__((noinline, optimize("O2")))
inline unsigned sad_rect_int_bounded(const uint8_t *src, int src_stride, const RefView &ref,
                                     int ox, int oy, int rw, int rh, int ix, int iy, unsigned limit) {
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + (oy + iy) * S + (ox + ix);
    unsigned s = 0;
    for (int y = 0; y < rh; ++y) {
        const uint8_t *sr = src + y * src_stride;
        const uint8_t *rr = base + y * S;
        for (int x = 0; x < rw; x += 4) {
            s += abs_diff_u8(sr[x + 0], rr[x + 0]) + abs_diff_u8(sr[x + 1], rr[x + 1]) +
                 abs_diff_u8(sr[x + 2], rr[x + 2]) + abs_diff_u8(sr[x + 3], rr[x + 3]);
        }
        if (s >= limit) return s;
    }
    return s;
}

inline unsigned satd_rect_qpel(const uint8_t *src, int src_stride, const RefView &ref,
                               int ox, int oy, int rw, int rh, int qx, int qy) {
    if (((qx | qy) & 3) == 0) {
        return satd_rect(src, src_stride,
                         ref.y + (oy + (qy >> 2)) * ref.y_stride + (ox + (qx >> 2)),
                         ref.y_stride, unsigned(rw), unsigned(rh));
    }
    uint8_t tmp[128];
    inter_predict_luma_rect(tmp, rw, ref, ox, oy, rw, rh, qx, qy);
    return satd_rect(src, src_stride, tmp, rw, unsigned(rw), unsigned(rh));
}

struct MvScore {
    unsigned cost;
    unsigned mvd_len;
    int qy, qx;
};

inline bool better_mv(const MvScore &a, const MvScore &b) {
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.mvd_len != b.mvd_len) return a.mvd_len < b.mvd_len;
    if (magnitude(a.qy) != magnitude(b.qy)) return magnitude(a.qy) < magnitude(b.qy);
    if (a.qy != b.qy) return a.qy < b.qy;
    if (magnitude(a.qx) != magnitude(b.qx)) return magnitude(a.qx) < magnitude(b.qx);
    return a.qx < b.qx;
}

#if defined(H264ENC_SLICE_I) || defined(H264ENC_SLICE_P)
#define H264_SLICE_OPT optimize("O2")
#else
#define H264_SLICE_OPT optimize("Os")
#endif

// Zero-multiply sliding-register bilinear qpel SAD for sub-MB search and BRISC partition lookahead.
__attribute__((noinline, optimize("Os")))
inline unsigned sad_rect_bilin_lookahead(const uint8_t *src, const RefView &ref,
                                         int ox, int oy, int rw, int rh,
                                         int qx, int qy, unsigned lim) {
    const int S = ref.y_stride;
    const int ix = floor_shift(qx, 2), iy = floor_shift(qy, 2);
    const int fx = qx & 3, fy = qy & 3;
    if (fx == 0 && fy == 0)
        return sad_rect_int_bounded(src, 16, ref, ox, oy, rw, rh, ix, iy, lim);
    const uint8_t *base = ref.y + (oy + iy) * S + (ox + ix);
    unsigned s = 0;
    if (fy == 0) {
        if (fx == 2) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src + y * 16, *r0 = base + y * S;
                int v0 = r0[0];
                for (int x = 0; x < rw; x += 4) {
                    const int v1 = r0[x + 1], v2 = r0[x + 2], v3 = r0[x + 3], v4 = r0[x + 4];
                    s += abs_diff_u8(sr[x + 0], (v0 + v1 + 1) >> 1)
                       + abs_diff_u8(sr[x + 1], (v1 + v2 + 1) >> 1)
                       + abs_diff_u8(sr[x + 2], (v2 + v3 + 1) >> 1)
                       + abs_diff_u8(sr[x + 3], (v3 + v4 + 1) >> 1);
                    v0 = v4;
                }
                if (s >= lim) return s;
            }
            return s;
        }
        const bool fx3 = (fx == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src + y * 16, *r0 = base + y * S;
            int v0 = r0[0];
            for (int x = 0; x < rw; x += 2) {
                const int v1 = r0[x + 1], v2 = r0[x + 2];
                const int p0 = ((fx3 ? v1 : v0) << 1) + v0 + v1 + 2;
                const int p1 = ((fx3 ? v2 : v1) << 1) + v1 + v2 + 2;
                s += abs_diff_u8(sr[x + 0], p0 >> 2)
                   + abs_diff_u8(sr[x + 1], p1 >> 2);
                v0 = v2;
            }
            if (s >= lim) return s;
        }
        return s;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
                for (int x = 0; x < rw; x += 4) {
                    s += abs_diff_u8(sr[x + 0], (int(r0[x + 0]) + int(r1[x + 0]) + 1) >> 1)
                       + abs_diff_u8(sr[x + 1], (int(r0[x + 1]) + int(r1[x + 1]) + 1) >> 1)
                       + abs_diff_u8(sr[x + 2], (int(r0[x + 2]) + int(r1[x + 2]) + 1) >> 1)
                       + abs_diff_u8(sr[x + 3], (int(r0[x + 3]) + int(r1[x + 3]) + 1) >> 1);
                }
                if (s >= lim) return s;
            }
            return s;
        }
        const bool swap_y = (fy == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *ra = base + (y + (swap_y ? 1 : 0)) * S;
            const uint8_t *rb = base + (y + (swap_y ? 0 : 1)) * S;
            for (int x = 0; x < rw; x += 2) {
                const int a0 = ra[x + 0], a1 = ra[x + 1];
                s += abs_diff_u8(sr[x + 0], ((a0 << 1) + a0 + int(rb[x + 0]) + 2) >> 2)
                   + abs_diff_u8(sr[x + 1], ((a1 << 1) + a1 + int(rb[x + 1]) + 2) >> 2);
            }
            if (s >= lim) return s;
        }
        return s;
    }
    if (fx == 2 && fy == 2) {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
            int c0 = int(r0[0]) + int(r1[0]);
            for (int x = 0; x < rw; x += 2) {
                const int c1 = int(r0[x + 1]) + int(r1[x + 1]);
                const int c2 = int(r0[x + 2]) + int(r1[x + 2]);
                s += abs_diff_u8(sr[x + 0], (c0 + c1 + 2) >> 2)
                   + abs_diff_u8(sr[x + 1], (c1 + c2 + 2) >> 2);
                c0 = c2;
            }
            if (s >= lim) return s;
        }
        return s;
    }
    const int wy0 = 4 - fy, wy1 = fy;
    const int wx0 = 4 - fx, wx1 = fx;
    for (int y = 0; y < rh; ++y) {
        const uint8_t *sr = src + y * 16, *r0 = base + y * S, *r1 = r0 + S;
        int t0 = wy0 * int(r0[0]) + wy1 * int(r1[0]);
        for (int x = 0; x < rw; ++x) {
            const int t1 = wy0 * int(r0[x + 1]) + wy1 * int(r1[x + 1]);
            s += abs_diff_u8(sr[x], (wx0 * t0 + wx1 * t1 + 8) >> 4);
            t0 = t1;
        }
        if (s >= lim) return s;
    }
    return s;
}

__attribute__((noinline, optimize("Os")))
inline void search_part_mv(const uint8_t *src_mb, const RefView &ref,
                           int ox, int oy, int rw, int rh,
                           int mvp_x, int mvp_y, int seed1_x, int seed1_y,
                           int qp, int &best_qx, int &best_qy, unsigned &out_satd,
                           bool has_hint = false, int hint_qx = 0, int hint_qy = 0) {
    const uint8_t *src = src_mb + oy * 16 + ox;
    const unsigned mv_weight = h264_sad_lambda[clamp_int(qp, 0, 51)];
    auto eval_bilin = [&](int qx, int qy, unsigned cap_cost) -> MvScore {
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_rect_bilin_lookahead(src, ref, ox, oy, rw, rh, qx, qy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };

    if (has_hint) {
        MvScore best = eval_bilin(hint_qx, hint_qy, 0x3fffffffu);
        auto try_q = [&](int qx, int qy) {
            qx = clamp_int(qx, -64, 64); qy = clamp_int(qy, -64, 64);
            if (qx == best.qx && qy == best.qy) return;
            const MvScore cand = eval_bilin(qx, qy, best.cost);
            if (better_mv(cand, best)) best = cand;
        };
        try_q(seed1_x, seed1_y);
        try_q(mvp_x, mvp_y);
        try_q(0, 0);
        best_qx = best.qx; best_qy = best.qy;
        const unsigned pen = mv_weight * (se_bits(best_qx - mvp_x) + se_bits(best_qy - mvp_y));
        out_satd = satd_rect_qpel(src, 16, ref, ox, oy, rw, rh, best_qx, best_qy) + pen;
        return;
    }

    auto eval_int = [&](int ix, int iy, unsigned cap_cost) -> MvScore {
        const int qx = 4 * ix, qy = 4 * iy;
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_rect_int_bounded(src, 16, ref, ox, oy, rw, rh, ix, iy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    MvScore best = eval_int(clamp_int(round_shift(seed1_x, 2), -16, 16),
                            clamp_int(round_shift(seed1_y, 2), -16, 16), 0x3fffffffu);
    auto try_seed = [&](int sx, int sy) {
        sx = clamp_int(sx, -16, 16); sy = clamp_int(sy, -16, 16);
        if (sx == (best.qx >> 2) && sy == (best.qy >> 2)) return;
        const MvScore cand = eval_int(sx, sy, best.cost);
        if (better_mv(cand, best)) best = cand;
    };
    try_seed(round_shift(mvp_x, 2), round_shift(mvp_y, 2));
    try_seed(0, 0);

    constexpr int step_dx[4]{0, 0, -1, 1};
    constexpr int step_dy[4]{-1, 1, 0, 0};
    constexpr int opp_dir[4]{1, 0, 3, 2};
    int skip_d = -1;
    for (unsigned iter = 0; iter < 8; ++iter) {
        MvScore next = best;
        int win_d = -1;
        const int bix = best.qx >> 2, biy = best.qy >> 2;
        for (unsigned d = 0; d < 4; ++d) {
            if (int(d) == skip_d) continue;
            const int nix = bix + step_dx[d], niy = biy + step_dy[d];
            if (nix < -16 || nix > 16 || niy < -16 || niy > 16) continue;
            const MvScore cand = eval_int(nix, niy, next.cost);
            if (better_mv(cand, next)) { next = cand; win_d = int(d); }
        }
        if (win_d < 0) break;
        best = next;
        skip_d = opp_dir[win_d];
    }
    if (seed1_x != best.qx || seed1_y != best.qy) {
        const MvScore s1 = eval_bilin(seed1_x, seed1_y, best.cost);
        if (better_mv(s1, best)) best = s1;
    }
    for (int step = 2; step >= 1; --step) {
        const int cx = best.qx, cy = best.qy;
        MvScore next = best;
        for (int d = 0; d < 4; ++d) {
            const int nx = cx + step * step_dx[d], ny = cy + step * step_dy[d];
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const MvScore cand = eval_bilin(nx, ny, next.cost);
            if (better_mv(cand, next)) next = cand;
        }
        best = next;
    }
    best_qx = best.qx; best_qy = best.qy;
    const unsigned pen = mv_weight * (se_bits(best_qx - mvp_x) + se_bits(best_qy - mvp_y));
    out_satd = satd_rect_qpel(src, 16, ref, ox, oy, rw, rh, best_qx, best_qy) + pen;
}

// BRISC lookahead sub-MB partition search (integer diamond + 4-dir bilinear qpel).
__attribute__((noinline, optimize("Os")))
inline void search_part_mv_lookahead(const uint8_t *src_mb, const RefView &ref,
                                     int ox, int oy, int rw, int rh,
                                     int seed_x, int seed_y, int prev_x, int prev_y,
                                     int qp, int16_t &out_qx, int16_t &out_qy) {
    const uint8_t *src = src_mb + oy * 16 + ox;
    const unsigned mv_weight = h264_sad_lambda[clamp_int(qp, 0, 51)];
    auto eval_int = [&](int ix, int iy, unsigned cap_cost) -> MvScore {
        const int qx = 4 * ix, qy = 4 * iy;
        const int mdx = qx - seed_x, mdy = qy - seed_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_rect_int_bounded(src, 16, ref, ox, oy, rw, rh, ix, iy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    MvScore best = eval_int(clamp_int(round_shift(seed_x, 2), -16, 16),
                            clamp_int(round_shift(seed_y, 2), -16, 16), 0x3fffffffu);
    auto try_seed = [&](int sx, int sy) {
        sx = clamp_int(sx, -16, 16); sy = clamp_int(sy, -16, 16);
        if (sx == (best.qx >> 2) && sy == (best.qy >> 2)) return;
        const MvScore cand = eval_int(sx, sy, best.cost);
        if (better_mv(cand, best)) best = cand;
    };
    try_seed(round_shift(prev_x, 2), round_shift(prev_y, 2));
    try_seed(0, 0);

    constexpr int step_dx[4]{0, 0, -1, 1};
    constexpr int step_dy[4]{-1, 1, 0, 0};
    constexpr int opp_dir[4]{1, 0, 3, 2};
    int skip_d = -1;
    for (unsigned iter = 0; iter < 6; ++iter) {
        MvScore next = best;
        int win_d = -1;
        const int bix = best.qx >> 2, biy = best.qy >> 2;
        for (unsigned d = 0; d < 4; ++d) {
            if (int(d) == skip_d) continue;
            const int nix = bix + step_dx[d], niy = biy + step_dy[d];
            if (nix < -16 || nix > 16 || niy < -16 || niy > 16) continue;
            const MvScore cand = eval_int(nix, niy, next.cost);
            if (better_mv(cand, next)) { next = cand; win_d = int(d); }
        }
        if (win_d < 0) break;
        best = next;
        skip_d = opp_dir[win_d];
    }
    auto eval_bilin = [&](int qx, int qy, unsigned cap_cost) -> MvScore {
        const int mdx = qx - seed_x, mdy = qy - seed_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_rect_bilin_lookahead(src, ref, ox, oy, rw, rh, qx, qy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    if (seed_x != best.qx || seed_y != best.qy) {
        const MvScore s1 = eval_bilin(seed_x, seed_y, best.cost);
        if (better_mv(s1, best)) best = s1;
    }
    for (int step = 2; step >= 1; --step) {
        const int cx = best.qx, cy = best.qy;
        MvScore next = best;
        for (int d = 0; d < 4; ++d) {
            const int nx = cx + step * step_dx[d], ny = cy + step * step_dy[d];
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const MvScore cand = eval_bilin(nx, ny, next.cost);
            if (better_mv(cand, next)) next = cand;
        }
        best = next;
    }
    out_qx = int16_t(best.qx);
    out_qy = int16_t(best.qy);
}



// Three-stage quarter-pel motion search: integer diamond, half-pel cache, and SATD subpel refinement.
#ifdef H264ENC_BRISC_WRITER
__attribute__((noinline, optimize("O2")))
#else
__attribute__((noinline, optimize("Os")))
#endif
inline void build_halfpel_cache(HalfPelCache &hc, const RefView &ref, int ix0, int iy0) {
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + iy0 * S + ix0;
    const bool has_left = ix0 > -16;
    const bool has_right = ix0 < 16;
    const bool has_top = iy0 > -16;
    const bool has_bot = iy0 < 16;
    const int hx_lo = has_left ? -1 : 0;
    const int hx_hi = has_right ? 15 : 14;
    const int hy_lo = has_top ? -1 : 0;
    const int hy_hi = has_bot ? 15 : 14;
    const int h_r_hi = hy_hi + 1;
    const int vx_hi = hx_hi + 1;

    // 1+2. Horizontal unrounded 6-tap hraw fused with clipped H (sliding 6-reg window, zero multiplies).
    for (int ry = hy_lo - 2; ry <= hy_hi + 3; ++ry) {
        const uint8_t *p = base + ry * S + hx_lo - 2;
        int16_t *hdst = hc.hraw[ry + 3];
        int a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4];
        const uint8_t *np = p + 5;
        if (ry >= hy_lo && ry <= h_r_hi) {
            uint8_t *Hdst = hc.H[ry + 1];
            for (int c = hx_lo; c <= hx_hi; ++c) {
                const int a5 = *np++;
                const int s = six_tap_comb(a0 + a5, a1 + a4, a2 + a3);
                hdst[c + 1] = int16_t(s);
                Hdst[c + 1] = clip_u8((s + 16) >> 5);
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        } else {
            for (int c = hx_lo; c <= hx_hi; ++c) {
                const int a5 = *np++;
                hdst[c + 1] = int16_t(six_tap_comb(a0 + a5, a1 + a4, a2 + a3));
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
            }
        }
    }
    // 3. Clipped vertical half-pel V (column-outer 6-reg sliding window, 1 load/px, zero multiplies).
    for (int c = hx_lo; c <= vx_hi; ++c) {
        const uint8_t *p = base + (hy_lo - 2) * S + c;
        int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S];
        const uint8_t *np = p + 5 * S;
        uint8_t *vd = &hc.V[hy_lo + 1][c + 1];
        for (int r = hy_lo; r <= hy_hi; ++r) {
            const int a5 = *np; np += S;
            *vd = clip_u8((six_tap_comb(a0 + a5, a1 + a4, a2 + a3) + 16) >> 5);
            vd += 18;
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5;
        }
    }
    // 4. Clipped diagonal half-pel J (column-outer 6-reg sliding window on hraw, 1 load/px, zero multiplies).
    for (int c = hx_lo; c <= hx_hi; ++c) {
        const int ci = c + 1;
        const int16_t *hp = &hc.hraw[hy_lo + 1][ci];
        int t0 = hp[0], t1 = hp[17], t2 = hp[34], t3 = hp[51], t4 = hp[68];
        const int16_t *nhp = hp + 85;
        uint8_t *jd = &hc.J[hy_lo + 1][ci];
        for (int r = hy_lo; r <= hy_hi; ++r) {
            const int t5 = *nhp; nhp += 17;
            *jd = clip_u8((six_tap_comb(t0 + t5, t1 + t4, t2 + t3) + 512) >> 10);
            jd += 17;
            t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5;
        }
    }
}

struct QpelPlanes {
    const uint8_t *a;
    const uint8_t *b;  // nullptr for integer or half-pel single-plane phases
    int sa;
    int sb;
};

inline QpelPlanes resolve_qpel_planes(const HalfPelCache &hc, const RefView &ref,
                                      int ix0, int iy0, int qx, int qy) {
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + iy0 * S + ix0;
    const int dx = floor_shift(qx, 2) - ix0;
    const int dy = floor_shift(qy, 2) - iy0;
    const unsigned fx = unsigned(qx & 3);
    const unsigned fy = unsigned(qy & 3);
    if (fy == 0) {
        if (fx == 0) return {base + dy * S + dx, nullptr, S, 0};
        if (fx == 2) return {&hc.H[dy + 1][dx + 1], nullptr, 17, 0};
        return {base + dy * S + dx + (fx == 3 ? 1 : 0), &hc.H[dy + 1][dx + 1], S, 17};
    }
    if (fx == 0) {
        if (fy == 2) return {&hc.V[dy + 1][dx + 1], nullptr, 18, 0};
        return {base + (dy + (fy == 3 ? 1 : 0)) * S + dx, &hc.V[dy + 1][dx + 1], S, 18};
    }
    if (fx == 2 && fy == 2)
        return {&hc.J[dy + 1][dx + 1], nullptr, 17, 0};
    if (fx == 2)
        return {&hc.H[dy + 1 + (fy == 3 ? 1 : 0)][dx + 1], &hc.J[dy + 1][dx + 1], 17, 17};
    if (fy == 2)
        return {&hc.V[dy + 1][dx + 1 + (fx == 3 ? 1 : 0)], &hc.J[dy + 1][dx + 1], 18, 17};
    return {
        &hc.H[dy + 1 + (fy == 3 ? 1 : 0)][dx + 1],
        &hc.V[dy + 1][dx + 1 + (fx == 3 ? 1 : 0)],
        17,
        18,
    };
}

__attribute__((noinline, optimize("O2")))
inline unsigned sad_16x16_cached_bounded(const uint8_t *src, const HalfPelCache &hc,
                                         const RefView &ref, int ix0, int iy0,
                                         int qx, int qy, unsigned limit) {
    const QpelPlanes qp = resolve_qpel_planes(hc, ref, ix0, iy0, qx, qy);
    unsigned s = 0;
    const uint8_t *sr = src, *pa = qp.a;
    if (!qp.b) {
        for (int y = 0; y < 16; ++y, sr += 16, pa += qp.sa) {
            for (int x = 0; x < 16; x += 4) {
                s += abs_diff_u8(sr[x + 0], pa[x + 0]) + abs_diff_u8(sr[x + 1], pa[x + 1]) +
                     abs_diff_u8(sr[x + 2], pa[x + 2]) + abs_diff_u8(sr[x + 3], pa[x + 3]);
            }
            if (s >= limit) return s;
        }
    } else {
        const uint8_t *pb = qp.b;
        for (int y = 0; y < 16; ++y, sr += 16, pa += qp.sa, pb += qp.sb) {
            for (int x = 0; x < 16; x += 4) {
                s += abs_diff_u8(sr[x + 0], (int(pa[x + 0]) + int(pb[x + 0]) + 1) >> 1) +
                     abs_diff_u8(sr[x + 1], (int(pa[x + 1]) + int(pb[x + 1]) + 1) >> 1) +
                     abs_diff_u8(sr[x + 2], (int(pa[x + 2]) + int(pb[x + 2]) + 1) >> 1) +
                     abs_diff_u8(sr[x + 3], (int(pa[x + 3]) + int(pb[x + 3]) + 1) >> 1);
            }
            if (s >= limit) return s;
        }
    }
    return s;
}

inline void copy_luma_from_cache(uint8_t *dst, const HalfPelCache &hc, const RefView &ref,
                                 int ix0, int iy0, int qx, int qy) {
    const QpelPlanes qp = resolve_qpel_planes(hc, ref, ix0, iy0, qx, qy);
    if (!qp.b) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *pa = qp.a + y * qp.sa;
            uint8_t *out = dst + y * 16;
            for (int x = 0; x < 16; ++x) out[x] = pa[x];
        }
    } else {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *pa = qp.a + y * qp.sa;
            const uint8_t *pb = qp.b + y * qp.sb;
            uint8_t *out = dst + y * 16;
            for (int x = 0; x < 16; ++x) out[x] = uint8_t((int(pa[x]) + int(pb[x]) + 1) >> 1);
        }
    }
}

struct MeHint {
    int16_t qx, qy;
    int16_t seed_x, seed_y;
    int16_t ph0x, ph0y, ph1x, ph1y;
    int16_t pv0x, pv0y, pv1x, pv1y;
    uint32_t sad;
    uint32_t has_part;
    volatile uint32_t token;
};

// BRISC lookahead ME: runs full integer diamond + half-pel cache + SATD qpel search on src16/ref,
// invoking poll() between stages so record_cb flushes stay low-latency and stale work exits early.
template<class PollFn>
__attribute__((noinline, optimize("O2")))
inline bool search_qpel_mv_lookahead(const uint8_t *src, HalfPelCache &hc, const RefView &ref,
                                     int mvp_x, int mvp_y, int qp,
                                     int &best_qx, int &best_qy, unsigned &out_sad,
                                     PollFn &&poll) {
    const unsigned mv_weight = h264_sad_lambda[clamp_int(qp, 0, 51)];
    auto eval_int = [&](int ix, int iy, unsigned cap_cost) -> MvScore {
        const int qx = 4 * ix, qy = 4 * iy;
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_16x16_int_bounded(src, ref, ix, iy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };

    MvScore best = eval_int(0, 0, 0x3fffffffu);
    const int pred_dx = clamp_int(round_shift(mvp_x, 2), -16, 16);
    const int pred_dy = clamp_int(round_shift(mvp_y, 2), -16, 16);
    if (pred_dx != 0 || pred_dy != 0) {
        const MvScore cand = eval_int(pred_dx, pred_dy, best.cost);
        if (better_mv(cand, best)) best = cand;
    }

    constexpr int step_dx[4]{0, 0, -1, 1};
    constexpr int step_dy[4]{-1, 1, 0, 0};
    constexpr int opp_dir[4]{1, 0, 3, 2};
    int skip_d = -1;
    for (unsigned iter = 0; iter < 32; ++iter) {
        if ((iter & 3u) == 3u && poll()) return false;
        MvScore next = best;
        int win_d = -1;
        const int bix = best.qx >> 2, biy = best.qy >> 2;
        for (unsigned d = 0; d < 4; ++d) {
            if (int(d) == skip_d) continue;
            const int nix = bix + step_dx[d], niy = biy + step_dy[d];
            if (nix < -16 || nix > 16 || niy < -16 || niy > 16) continue;
            const MvScore cand = eval_int(nix, niy, next.cost);
            if (better_mv(cand, next)) { next = cand; win_d = int(d); }
        }
        if (win_d < 0) break;
        best = next;
        skip_d = opp_dir[win_d];
    }

    const unsigned int_pen = mv_weight * (se_bits(best.qx - mvp_x) + se_bits(best.qy - mvp_y));
    const unsigned int_sad = best.cost > int_pen ? (best.cost - int_pen) : 0u;
    if (int_sad <= 192u) {
        best_qx = best.qx; best_qy = best.qy;
        out_sad = int_sad;
        return true;
    }
    if (poll()) return false;

    const int ix0 = best.qx >> 2, iy0 = best.qy >> 2;
    build_halfpel_cache(hc, ref, ix0, iy0);
    if (poll()) return false;

    constexpr int off8_x[8]{0, 0, -1, 1, -1, 1, -1, 1};
    constexpr int off8_y[8]{-1, 1, 0, 0, -1, -1, 1, 1};
    auto eval_cached_sad = [&](int qx, int qy, unsigned cap_cost) -> MvScore {
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_16x16_cached_bounded(src, hc, ref, ix0, iy0, qx, qy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    auto eval_cached_satd = [&](int qx, int qy) -> MvScore {
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const QpelPlanes qp_p = resolve_qpel_planes(hc, ref, ix0, iy0, qx, qy);
        const unsigned s = qp_p.b
            ? satd_16x16_avg(src, qp_p.a, qp_p.sa, qp_p.b, qp_p.sb)
            : satd_rect(src, 16, qp_p.a, qp_p.sa, 16, 16);
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };

    MvScore best_satd = eval_cached_satd(best.qx, best.qy);
    unsigned best_true_sad = int_sad;
    for (int step = 2; step >= 1; --step) {
        if (step == 1 && poll()) return false;
        const int cx = best_satd.qx, cy = best_satd.qy;
        MvScore sad_top = {0xffffffffu, 0, cy, cx};
        MvScore sad_sec = {0xffffffffu, 0, cy, cx};
        for (int d = 0; d < 8; ++d) {
            const int nx = cx + step * off8_x[d], ny = cy + step * off8_y[d];
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const MvScore cand = eval_cached_sad(nx, ny, sad_sec.cost);
            if (better_mv(cand, sad_top)) { sad_sec = sad_top; sad_top = cand; }
            else if (better_mv(cand, sad_sec)) { sad_sec = cand; }
        }
        MvScore next_satd = best_satd;
        if (sad_top.cost < 0xffffffffu) {
            const MvScore c1 = eval_cached_satd(sad_top.qx, sad_top.qy);
            if (better_mv(c1, next_satd)) {
                next_satd = c1;
                const unsigned p1 = mv_weight * (se_bits(sad_top.qx - mvp_x) + se_bits(sad_top.qy - mvp_y));
                best_true_sad = sad_top.cost > p1 ? (sad_top.cost - p1) : 0u;
            }
        }
        if (sad_sec.cost < 0xffffffffu) {
            const MvScore c2 = eval_cached_satd(sad_sec.qx, sad_sec.qy);
            if (better_mv(c2, next_satd)) {
                next_satd = c2;
                const unsigned p2 = mv_weight * (se_bits(sad_sec.qx - mvp_x) + se_bits(sad_sec.qy - mvp_y));
                best_true_sad = sad_sec.cost > p2 ? (sad_sec.cost - p2) : 0u;
            }
        }
        best_satd = next_satd;
    }

    best_qx = best_satd.qx; best_qy = best_satd.qy;
    out_sad = best_true_sad;
    return true;
}

template<class Math>
__attribute__((noinline, optimize("Os")))
inline void search_qpel_mv(Pixels &w, const RefView &ref, int mvp_x, int mvp_y,
                           int qp, Math &, int &best_qx, int &best_qy,
                           unsigned *out_best_sad = nullptr,
                           const MotionInfo *mv_a = nullptr, const MotionInfo *mv_b = nullptr,
                           const MotionInfo *mv_c = nullptr,
                           const MeHint *hint = nullptr,
                           const uint8_t *skip_luma = nullptr, int skip_qx = 999, int skip_qy = 999,
                           bool has_skip_int_sad = false, unsigned skip_int_sad = 0u) {
    const unsigned mv_weight = h264_sad_lambda[clamp_int(qp, 0, 51)];
    auto fill_pred = [&](int qx, int qy) {
        if (skip_luma && qx == skip_qx && qy == skip_qy) {
            const auto *s32 = reinterpret_cast<const uint32_t *>(skip_luma);
            auto *d32 = reinterpret_cast<uint32_t *>(w.prediction);
            for (unsigned i = 0; i < 64; ++i) d32[i] = s32[i];
        } else {
            inter_predict_luma_qpel(w.prediction, ref, qx, qy);
        }
    };
    auto eval_int = [&](int ix, int iy, unsigned cap_cost) -> MvScore {
        const int qx = 4 * ix, qy = 4 * iy;
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        unsigned s;
        if (!lim) s = 1u;
        else if (has_skip_int_sad && ix == (skip_qx >> 2) && iy == (skip_qy >> 2)) s = skip_int_sad;
        else s = sad_16x16_int_bounded(w.source, ref, ix, iy, lim);
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };

    MvScore best = eval_int(0, 0, 0x3fffffffu);
    int8_t tested_x[6]{0}, tested_y[6]{0};
    unsigned n_tested = 1u;
    const int pred_dx = clamp_int(round_shift(mvp_x, 2), -16, 16);
    const int pred_dy = clamp_int(round_shift(mvp_y, 2), -16, 16);
    auto try_seed = [&](int sx, int sy) {
        sx = clamp_int(sx, -16, 16);
        sy = clamp_int(sy, -16, 16);
        for (unsigned k = 0; k < n_tested; ++k) {
            if (int(tested_x[k]) == sx && int(tested_y[k]) == sy) return;
        }
        tested_x[n_tested] = int8_t(sx);
        tested_y[n_tested] = int8_t(sy);
        ++n_tested;
        const MvScore cand = eval_int(sx, sy, best.cost);
        if (better_mv(cand, best)) best = cand;
    };
    if (pred_dx != 0 || pred_dy != 0) try_seed(pred_dx, pred_dy);
    if (mv_a && mv_a->is_inter) try_seed(round_shift(mv_a->mv_x[1], 2), round_shift(mv_a->mv_y[1], 2));
    if (mv_b && mv_b->is_inter) try_seed(round_shift(mv_b->mv_x[2], 2), round_shift(mv_b->mv_y[2], 2));
    if (mv_c && mv_c->is_inter) try_seed(round_shift(mv_c->mv_x[2], 2), round_shift(mv_c->mv_y[2], 2));
    if (hint) {
        const int hix = clamp_int(round_shift(int(hint->qx), 2), -16, 16);
        const int hiy = clamp_int(round_shift(int(hint->qy), 2), -16, 16);
        try_seed(hix, hiy);
        const unsigned hpen = mv_weight * (se_bits(int(hint->qx) - mvp_x) + se_bits(int(hint->qy) - mvp_y));
        const unsigned hcost = hint->sad + hpen;
        const int bix = best.qx >> 2, biy = best.qy >> 2;
        if ((magnitude(bix - hix) <= 1 && magnitude(biy - hiy) <= 1) || hcost <= best.cost) {
            if (hcost <= best.cost) {
                best_qx = int(hint->qx); best_qy = int(hint->qy);
                fill_pred(best_qx, best_qy);
                if (out_best_sad) *out_best_sad = hint->sad;
                return;
            }
            const unsigned ipen = mv_weight * (se_bits(best.qx - mvp_x) + se_bits(best.qy - mvp_y));
            best_qx = best.qx; best_qy = best.qy;
            fill_pred(best_qx, best_qy);
            if (out_best_sad) *out_best_sad = best.cost > ipen ? (best.cost - ipen) : 0u;
            return;
        }
    }

    constexpr int step_dx[4]{0, 0, -1, 1};
    constexpr int step_dy[4]{-1, 1, 0, 0};
    constexpr int opp_dir[4]{1, 0, 3, 2};
    int skip_d = -1;
    for (unsigned iter = 0; iter < 32; ++iter) {
        MvScore next = best;
        int win_d = -1;
        const int bix = best.qx >> 2, biy = best.qy >> 2;
        for (unsigned d = 0; d < 4; ++d) {
            if (int(d) == skip_d) continue;
            const int nix = bix + step_dx[d], niy = biy + step_dy[d];
            if (nix < -16 || nix > 16 || niy < -16 || niy > 16) continue;
            const MvScore cand = eval_int(nix, niy, next.cost);
            if (better_mv(cand, next)) { next = cand; win_d = int(d); }
        }
        if (win_d < 0) break;
        best = next;
        skip_d = opp_dir[win_d];
    }

    const unsigned int_pen = mv_weight * (se_bits(best.qx - mvp_x) + se_bits(best.qy - mvp_y));
    const unsigned int_sad = best.cost > int_pen ? (best.cost - int_pen) : 0u;
    if (int_sad <= 192u) {
        best_qx = best.qx; best_qy = best.qy;
        inter_predict_luma_qpel(w.prediction, ref, best_qx, best_qy);
        if (out_best_sad) *out_best_sad = int_sad;
        return;
    }

    const int ix0 = best.qx >> 2, iy0 = best.qy >> 2;
    build_halfpel_cache(w.hcache, ref, ix0, iy0);
    constexpr int off8_x[8]{0, 0, -1, 1, -1, 1, -1, 1};
    constexpr int off8_y[8]{-1, 1, 0, 0, -1, -1, 1, 1};
    auto eval_cached_sad = [&](int qx, int qy, unsigned cap_cost) -> MvScore {
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_16x16_cached_bounded(w.source, w.hcache, ref, ix0, iy0, qx, qy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    auto eval_cached_satd = [&](int qx, int qy) -> MvScore {
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const QpelPlanes qp_p = resolve_qpel_planes(w.hcache, ref, ix0, iy0, qx, qy);
        const unsigned s = qp_p.b
            ? satd_16x16_avg(w.source, qp_p.a, qp_p.sa, qp_p.b, qp_p.sb)
            : satd_rect(w.source, 16, qp_p.a, qp_p.sa, 16, 16);
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    MvScore best_satd = eval_cached_satd(best.qx, best.qy);
    unsigned best_true_sad = int_sad;
    for (int step = 2; step >= 1; --step) {
        const int cx = best_satd.qx, cy = best_satd.qy;
        MvScore sad_top = {0xffffffffu, 0, cy, cx};
        MvScore sad_sec = {0xffffffffu, 0, cy, cx};
        for (int d = 0; d < 8; ++d) {
            const int nx = cx + step * off8_x[d], ny = cy + step * off8_y[d];
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const MvScore cand = eval_cached_sad(nx, ny, sad_sec.cost);
            if (better_mv(cand, sad_top)) { sad_sec = sad_top; sad_top = cand; }
            else if (better_mv(cand, sad_sec)) { sad_sec = cand; }
        }
        MvScore next_satd = best_satd;
        if (sad_top.cost < 0xffffffffu) {
            const MvScore c1 = eval_cached_satd(sad_top.qx, sad_top.qy);
            if (better_mv(c1, next_satd)) {
                next_satd = c1;
                const unsigned p1 = mv_weight * (se_bits(sad_top.qx - mvp_x) + se_bits(sad_top.qy - mvp_y));
                best_true_sad = sad_top.cost > p1 ? (sad_top.cost - p1) : 0u;
            }
        }
        if (sad_sec.cost < 0xffffffffu) {
            const MvScore c2 = eval_cached_satd(sad_sec.qx, sad_sec.qy);
            if (better_mv(c2, next_satd)) {
                next_satd = c2;
                const unsigned p2 = mv_weight * (se_bits(sad_sec.qx - mvp_x) + se_bits(sad_sec.qy - mvp_y));
                best_true_sad = sad_sec.cost > p2 ? (sad_sec.cost - p2) : 0u;
            }
        }
        best_satd = next_satd;
    }

    best_qx = best_satd.qx; best_qy = best_satd.qy;
    copy_luma_from_cache(w.prediction, w.hcache, ref, ix0, iy0, best_qx, best_qy);
    if (out_best_sad) *out_best_sad = best_true_sad;
}

inline void wait_me_hint_token(const MeHint *hint, uint32_t hint_token) {
    if (!hint || !hint_token) return;
    for (;;) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        invalidate_l1_cache();
        if (hint->token == hint_token) break;
        asm volatile("nop");
#else
        if (hint->token == hint_token) break;
#endif
    }
}

template<class Math>
__attribute__((noinline, optimize("O2")))
void eval_p_submb_part(Pixels &w, Record &out, unsigned &best_rd, const RefView &ref,
                       const MotionInfo *mv_a, const MotionInfo *mv_b,
                       const MotionInfo *mv_c, const MotionInfo *mv_d,
                       int best_qx, int best_qy, int mvp_x, int mvp_y,
                       int qp, unsigned lambda, Math &math, const MeHint *hint) {
    const unsigned mv_w = h264_sad_lambda[clamp_int(qp, 0, 51)];
    const unsigned satd_16 = satd_rect(w.source, 16, w.prediction, 16, 16, 16) +
                             mv_w * (se_bits(best_qx - mvp_x) + se_bits(best_qy - mvp_y));
    const bool hp = hint && (hint->has_part != 0u);
    int q0x_h = 0, q0y_h = 0, q1x_h = 0, q1y_h = 0, m0x_h = 0, m0y_h = 0, m1x_h = 0, m1y_h = 0;
    unsigned s0_h = 0, s1_h = 0;
    unsigned cost_h = 0x3fffffffu;
    predict_mvp_16x8(mv_a, mv_b, mv_c, mv_d, 0, 0, 0, m0x_h, m0y_h);
    search_part_mv(w.source, ref, 0, 0, 16, 8, m0x_h, m0y_h, best_qx, best_qy, qp, q0x_h, q0y_h, s0_h,
                   hp, hp ? int(hint->ph0x) : 0, hp ? int(hint->ph0y) : 0);
    if (s0_h < satd_16) {
        predict_mvp_16x8(mv_a, mv_b, mv_c, mv_d, 1, q0x_h, q0y_h, m1x_h, m1y_h);
        search_part_mv(w.source, ref, 0, 8, 16, 8, m1x_h, m1y_h, best_qx, best_qy, qp, q1x_h, q1y_h, s1_h,
                       hp, hp ? int(hint->ph1x) : 0, hp ? int(hint->ph1y) : 0);
        cost_h = (q0x_h == q1x_h && q0y_h == q1y_h) ? 0x3fffffffu : (s0_h + s1_h);
    }

    const unsigned limit_v = (cost_h < satd_16) ? cost_h : satd_16;
    int q0x_v = 0, q0y_v = 0, q1x_v = 0, q1y_v = 0, m0x_v = 0, m0y_v = 0, m1x_v = 0, m1y_v = 0;
    unsigned s0_v = 0, s1_v = 0;
    unsigned cost_v = 0x3fffffffu;
    predict_mvp_8x16(mv_a, mv_b, mv_c, mv_d, 0, 0, 0, m0x_v, m0y_v);
    search_part_mv(w.source, ref, 0, 0, 8, 16, m0x_v, m0y_v, best_qx, best_qy, qp, q0x_v, q0y_v, s0_v,
                   hp, hp ? int(hint->pv0x) : 0, hp ? int(hint->pv0y) : 0);
    if (s0_v < limit_v) {
        predict_mvp_8x16(mv_a, mv_b, mv_c, mv_d, 1, q0x_v, q0y_v, m1x_v, m1y_v);
        search_part_mv(w.source, ref, 8, 0, 8, 16, m1x_v, m1y_v, best_qx, best_qy, qp, q1x_v, q1y_v, s1_v,
                       hp, hp ? int(hint->pv1x) : 0, hp ? int(hint->pv1y) : 0);
        cost_v = (q0x_v == q1x_v && q0y_v == q1y_v) ? 0x3fffffffu : (s0_v + s1_v);
    }

    const unsigned best_part_cost = cost_h <= cost_v ? cost_h : cost_v;
    const bool try_h = cost_h <= cost_v && best_part_cost < satd_16;
    const bool try_v = cost_v < cost_h && best_part_cost < satd_16;
    if (try_h || try_v) {
        Record part_rec{};
        if (try_h) {
            part_rec.mb_kind = mb_p16x8;
            part_rec.motion = {{int16_t(q0x_h), int16_t(q0x_h), int16_t(q1x_h), int16_t(q1x_h)},
                                {int16_t(q0y_h), int16_t(q0y_h), int16_t(q1y_h), int16_t(q1y_h)}, 1, {0, 0, 0}};
            part_rec.mvd_x = int16_t(q0x_h - m0x_h); part_rec.mvd_y = int16_t(q0y_h - m0y_h);
            part_rec.mvd2_x = int16_t(q1x_h - m1x_h); part_rec.mvd2_y = int16_t(q1y_h - m1y_h);
            inter_predict_luma_rect(w.prediction, 16, ref, 0, 0, 16, 8, q0x_h, q0y_h);
            inter_predict_luma_rect(w.prediction + 128, 16, ref, 0, 8, 16, 8, q1x_h, q1y_h);
            inter_predict_chroma_rect(w.prediction + 256, 8, ref.u, ref.uv_stride, 0, 0, 8, 4, q0x_h, q0y_h);
            inter_predict_chroma_rect(w.prediction + 256 + 32, 8, ref.u, ref.uv_stride, 0, 4, 8, 4, q1x_h, q1y_h);
            inter_predict_chroma_rect(w.prediction + 320, 8, ref.v, ref.uv_stride, 0, 0, 8, 4, q0x_h, q0y_h);
            inter_predict_chroma_rect(w.prediction + 320 + 32, 8, ref.v, ref.uv_stride, 0, 4, 8, 4, q1x_h, q1y_h);
        } else {
            part_rec.mb_kind = mb_p8x16;
            part_rec.motion = {{int16_t(q0x_v), int16_t(q1x_v), int16_t(q0x_v), int16_t(q1x_v)},
                                {int16_t(q0y_v), int16_t(q1y_v), int16_t(q0y_v), int16_t(q1y_v)}, 1, {0, 0, 0}};
            part_rec.mvd_x = int16_t(q0x_v - m0x_v); part_rec.mvd_y = int16_t(q0y_v - m0y_v);
            part_rec.mvd2_x = int16_t(q1x_v - m1x_v); part_rec.mvd2_y = int16_t(q1y_v - m1y_v);
            inter_predict_luma_rect(w.prediction, 16, ref, 0, 0, 8, 16, q0x_v, q0y_v);
            inter_predict_luma_rect(w.prediction + 8, 16, ref, 8, 0, 8, 16, q1x_v, q1y_v);
            inter_predict_chroma_rect(w.prediction + 256, 8, ref.u, ref.uv_stride, 0, 0, 4, 8, q0x_v, q0y_v);
            inter_predict_chroma_rect(w.prediction + 256 + 4, 8, ref.u, ref.uv_stride, 4, 0, 4, 8, q1x_v, q1y_v);
            inter_predict_chroma_rect(w.prediction + 320, 8, ref.v, ref.uv_stride, 0, 0, 4, 8, q0x_v, q0y_v);
            inter_predict_chroma_rect(w.prediction + 320 + 4, 8, ref.v, ref.uv_stride, 4, 0, 4, 8, q1x_v, q1y_v);
        }
        part_rec.luma_mode = 0; part_rec.chroma_mode = 0;
        finish_inter_from_pred(w, part_rec, qp, math);
        const unsigned rd_part = fast_sse_u8(w.source, part_rec.pixels, 384) + lambda * estimate_bits(part_rec, true);
        if (rd_part < best_rd) {
            best_rd = rd_part;
            out = part_rec;
        }
    }
}

template<class Math>
__attribute__((noinline, optimize("O2")))
bool eval_p_intra16_fallback(Pixels &w, Record &out, unsigned best_rd,
                             const Edges *above, const Edges *left,
                             unsigned inter_sad_y, int qp, unsigned lambda,
                             Math &math, const uint8_t *tl) {
    unsigned intra_sad_y = 0;
    const Mode lmode = decide(w, 0, 1, above, left, math, &intra_sad_y, tl);
    if (intra_sad_y * 4u >= inter_sad_y * 5u) return false;
    Record intra{};
    intra.mb_kind = mb_i16;
    intra.motion = make_motion_uniform(0, 0, 0);
    intra.mvd_x = intra.mvd_y = intra.mvd2_x = intra.mvd2_y = 0;
    intra.luma_mode = uint8_t(lmode == plane ? 3u : 2u - unsigned(lmode));
    intra.chroma_mode = uint8_t(decide(w, 1, 3, above, left, math, nullptr, tl));
    math.transform(w.blocks, w.source, w.prediction);
    const int uv_qp = chroma_qp(qp);
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned span = p ? 2 : 4, offset = block_offset(p);
        const int q = p ? uv_qp : qp;
        const int inv = inverse_multiplier[q % 6][0] * (1 << (q / 6));
        int values[16];
        for (unsigned i = 0; i < span * span; ++i)
            values[i] = w.blocks[offset + i][0];
        hadamard(values, span);
        for (unsigned i = 0; i < span * span; ++i) {
            const int v = p ? values[i] : round_shift(values[i], 1);
            values[i] = intra.dc[p][i] = int16_t(quantize(v, multiplier[q % 6][0], 16 + q / 6));
        }
        hadamard(values, span);
        for (unsigned i = 0; i < span * span; ++i)
            w.blocks[offset + i][0] = p ? floor_shift(values[i] * inv, 1)
                                        : round_shift(values[i] * inv, 2);
    }
    math.scale_ac(intra, w.blocks, qp, uv_qp);
    intra.luma_cbp = 0;
    intra.chroma_cbp = 0;
    for (unsigned i = 0; i < 16; ++i)
        intra.luma_cbp |= intra.nz[i] != 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (intra.dc[p][i] && !intra.chroma_cbp) intra.chroma_cbp = 1;
            if (intra.nz[block_offset(p) + i]) intra.chroma_cbp = 2;
        }
    }
    math.reconstruct(intra.pixels, w.blocks, w.prediction, &intra, false);
    store_edges(intra);
    const unsigned rd_intra = fast_sse_u8(w.source, intra.pixels, 384) + lambda * estimate_bits(intra, true);
    if (rd_intra < best_rd) {
        out = intra;
        return true;
    }
    return false;
}

__attribute__((noinline, H264_SLICE_OPT))
inline unsigned sse_sad_16x16_strided(const uint8_t *src, const uint8_t *ref, int r_str,
                                      unsigned &out_sad) {
    unsigned sse = 0u, sad = 0u;
    for (int y = 0; y < 16; ++y) {
        const uint8_t *sr = src + y * 16, *rr = ref + y * r_str;
        for (int x = 0; x < 16; x += 4) {
            const int d0 = int(sr[x + 0]) - int(rr[x + 0]);
            const int d1 = int(sr[x + 1]) - int(rr[x + 1]);
            const int d2 = int(sr[x + 2]) - int(rr[x + 2]);
            const int d3 = int(sr[x + 3]) - int(rr[x + 3]);
            sse += unsigned(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            sad += unsigned(magnitude(d0) + magnitude(d1) + magnitude(d2) + magnitude(d3));
        }
    }
    out_sad = sad;
    return sse;
}

__attribute__((noinline, H264_SLICE_OPT))
inline unsigned sse_plane_8x8_strided(const uint8_t *src, const uint8_t *ref, int r_str) {
    unsigned sse = 0u;
    for (int y = 0; y < 8; ++y) {
        const uint8_t *sr = src + y * 8, *rr = ref + y * r_str;
        for (int x = 0; x < 8; x += 4) {
            const int d0 = int(sr[x + 0]) - int(rr[x + 0]);
            const int d1 = int(sr[x + 1]) - int(rr[x + 1]);
            const int d2 = int(sr[x + 2]) - int(rr[x + 2]);
            const int d3 = int(sr[x + 3]) - int(rr[x + 3]);
            sse += unsigned(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        }
    }
    return sse;
}

__attribute__((noinline, optimize("Os")))
inline void commit_pskip(Record &out, const RefView &ref, int skip_x, int skip_y,
                         const uint8_t *sp, bool sp_y_loaded, bool sp_uv_loaded,
                         const uint8_t *wpred) {
    out.mb_kind = mb_pskip;
    out.motion = make_motion_uniform(skip_x, skip_y, 1);
    out.mvd_x = out.mvd_y = out.mvd2_x = out.mvd2_y = 0;
    out.luma_cbp = 0;
    out.chroma_cbp = 0;
    __builtin_memset(out.nz, 0, 24);
    if (wpred) {
        __builtin_memcpy(out.pixels, wpred, 384);
        return;
    }
    if (sp_y_loaded) __builtin_memcpy(out.pixels, sp, 256);
    else inter_predict_luma_qpel(out.pixels, ref, skip_x, skip_y);
    if (sp_uv_loaded) __builtin_memcpy(out.pixels + 256, sp + 256, 128);
    else {
        inter_predict_chroma(out.pixels + 256, ref.u, ref.uv_stride, skip_x, skip_y);
        inter_predict_chroma(out.pixels + 320, ref.v, ref.uv_stride, skip_x, skip_y);
    }
}

template<class Math>
__attribute__((noinline, optimize("O2")))
inline void analyze_p(Pixels &w, Record &out, const RefView &ref,
                      const Edges *above, const Edges *left,
                      const MotionInfo *mv_a, const MotionInfo *mv_b,
                      const MotionInfo *mv_c, const MotionInfo *mv_d,
                      int qp, Math &math, const uint8_t *tl = nullptr,
                      const MeHint *hint = nullptr, uint32_t hint_token = 0u) {
    int mvp_x = 0, mvp_y = 0, skip_x = 0, skip_y = 0;
    predict_mvp(mv_a, mv_b, mv_c, mv_d, mvp_x, mvp_y, skip_x, skip_y);
    const unsigned lambda = h264_rdo_lambda[clamp_int(qp, 0, 51)];

    bool have_skip_y = false, have_skip_tot = false;
    bool sp_y_loaded = false, sp_uv_loaded = false;
    bool has_skip_int_sad = false;
    uint8_t sp[384];
    unsigned skip_y_sse = 0, skip_tot_sse = 0, skip_int_sad = 0;
    const bool skip_int_y = ((skip_x | skip_y) & 3) == 0;
    const bool skip_int_uv = ((skip_x | skip_y) & 7) == 0;
    if (skip_x >= -64 && skip_x <= 64 && skip_y >= -64 && skip_y <= 64) {
        if (skip_int_y) {
            const uint8_t *ry = ref.y + (skip_y >> 2) * ref.y_stride + (skip_x >> 2);
            skip_y_sse = sse_sad_16x16_strided(w.source, ry, ref.y_stride, skip_int_sad);
            has_skip_int_sad = true;
        } else {
            inter_predict_luma_qpel(sp, ref, skip_x, skip_y);
            skip_y_sse = fast_sse_u8(w.source, sp, 256);
            sp_y_loaded = true;
        }
        have_skip_y = true;
        if (skip_y_sse <= lambda * 28u) {
            if (skip_int_uv) {
                const int uv_off = (skip_y >> 3) * ref.uv_stride + (skip_x >> 3);
                skip_tot_sse = skip_y_sse
                             + sse_plane_8x8_strided(w.source + 256, ref.u + uv_off, ref.uv_stride)
                             + sse_plane_8x8_strided(w.source + 320, ref.v + uv_off, ref.uv_stride);
            } else {
                inter_predict_chroma(sp + 256, ref.u, ref.uv_stride, skip_x, skip_y);
                inter_predict_chroma(sp + 320, ref.v, ref.uv_stride, skip_x, skip_y);
                skip_tot_sse = skip_y_sse + fast_sse_u8(w.source + 256, sp + 256, 128);
                sp_uv_loaded = true;
            }
            have_skip_tot = true;
            if (skip_tot_sse <= lambda * 36u) {
                commit_pskip(out, ref, skip_x, skip_y, sp, sp_y_loaded, sp_uv_loaded, nullptr);
                store_edges(out);
                return;
            }
        }
    }

    wait_me_hint_token(hint, hint_token);
    int best_qx = 0, best_qy = 0;
    unsigned inter_sad_y = 0;
    search_qpel_mv(w, ref, mvp_x, mvp_y, qp, math, best_qx, best_qy, &inter_sad_y, mv_a, mv_b, mv_c, hint,
                   sp_y_loaded ? sp : nullptr, skip_x, skip_y, has_skip_int_sad, skip_int_sad);

    // Candidate 1: P_L0_16x16 with quarter-pel MV (luma already in w.prediction!)
    encode_inter_candidate(w, out, ref, best_qx, best_qy, mvp_x, mvp_y, qp, math, true);
    unsigned best_rd = fast_sse_u8(w.source, out.pixels, 384) + lambda * estimate_bits(out, true);

    // Candidate 2: Implicit P_Skip reusing cached luma/chroma skip prediction (zero duplicate MC!)
    bool skip_ok = false;
    bool use_wpred = false;
    unsigned rd_skip = 0xffffffffu;
    if (best_qx == skip_x && best_qy == skip_y) {
        use_wpred = true;
        rd_skip = fast_sse_u8(w.source, w.prediction, 384) + lambda;
        skip_ok = true;
    } else if (have_skip_tot) {
        rd_skip = skip_tot_sse + lambda;
        skip_ok = true;
    } else if (have_skip_y && skip_y_sse + lambda <= best_rd) {
        if (skip_int_uv) {
            const int uv_off = (skip_y >> 3) * ref.uv_stride + (skip_x >> 3);
            const unsigned skip_yu = skip_y_sse + sse_plane_8x8_strided(w.source + 256, ref.u + uv_off, ref.uv_stride);
            if (skip_yu + lambda <= best_rd) {
                rd_skip = skip_yu + sse_plane_8x8_strided(w.source + 320, ref.v + uv_off, ref.uv_stride) + lambda;
                skip_ok = true;
            }
        } else {
            inter_predict_chroma(sp + 256, ref.u, ref.uv_stride, skip_x, skip_y);
            const unsigned skip_yu = skip_y_sse + fast_sse_u8(w.source + 256, sp + 256, 64);
            if (skip_yu + lambda <= best_rd) {
                inter_predict_chroma(sp + 320, ref.v, ref.uv_stride, skip_x, skip_y);
                rd_skip = skip_yu + fast_sse_u8(w.source + 320, sp + 320, 64) + lambda;
                sp_uv_loaded = true;
                skip_ok = true;
            }
        }
    }
    if (skip_ok && rd_skip <= best_rd) {
        best_rd = rd_skip;
        commit_pskip(out, ref, skip_x, skip_y, sp, sp_y_loaded, sp_uv_loaded,
                     use_wpred ? w.prediction : nullptr);
    }

    // Candidate 2b: P_L0_L0_16x8 and P_L0_L0_8x16 sub-MB partitions (outlined cold path)
    if (out.mb_kind != mb_pskip && inter_sad_y > 768u)
        eval_p_submb_part(w, out, best_rd, ref, mv_a, mv_b, mv_c, mv_d,
                          best_qx, best_qy, mvp_x, mvp_y, qp, lambda, math, hint);

    // Candidate 3: Intra_16x16 fallback (outlined cold path)
    if (out.mb_kind != mb_pskip && inter_sad_y > 256u &&
        eval_p_intra16_fallback(w, out, best_rd, above, left, inter_sad_y, qp, lambda, math, tl))
        return;

    store_edges(out);
}

template<class Math>
inline void analyze_p(Pixels &w, Record &out, const RefWindow &ref,
                      const Edges *above, const Edges *left,
                      const MotionInfo *mv_a, const MotionInfo *mv_b,
                      const MotionInfo *mv_c, const MotionInfo *mv_d,
                      int qp, Math &math, const uint8_t *tl = nullptr) {
    analyze_p(w, out, make_ref_view(ref), above, left, mv_a, mv_b, mv_c, mv_d, qp, math, tl);
}

template<class Math>
inline void analyze(Pixels &w, Record &out, const Edges *above, const Edges *left,
                    int qp, Math &math) {
    analyze_i16(w, out, above, left, qp, math);
}

inline DeblockMeta make_deblock_meta(const Record &r) {
    uint16_t nz_mask = 0;
    for (unsigned b = 0; b < 16; ++b) {
        if (r.nz[b])
            nz_mask |= uint16_t(1u << b);
    }
    const uint8_t pm = (r.mb_kind == mb_p16x8) ? 1u : ((r.mb_kind == mb_p8x16) ? 2u : 0u);
    const unsigned q1 = (pm == 1u) ? 2u : ((pm == 2u) ? 1u : 0u);
    return {
        {r.motion.mv_x[0], r.motion.mv_x[q1]},
        {r.motion.mv_y[0], r.motion.mv_y[q1]},
        uint8_t(r.mb_kind == mb_i16 ? 1 : 0),
        pm,
        uint8_t(nz_mask & 0xffu),
        uint8_t(nz_mask >> 8),
        {0, 0, 0, 0},
    };
}

}  // namespace h264enc
