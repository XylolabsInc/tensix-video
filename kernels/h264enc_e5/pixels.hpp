// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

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

inline constexpr uint8_t se_bits_lut[129] = {
    1,3,3,5,5,5,5,7,7,7,7,7,7,7,7,9,
    9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,11,
    11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,
    11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,13,
    13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,
    13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,
    13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,
    13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,15,
    15
};
inline unsigned se_bits(int v) {
    const unsigned a = unsigned(magnitude(v));
    if (a <= 128u) return se_bits_lut[a];
    return ue_bits(v <= 0 ? unsigned(-2 * v) : unsigned(2 * v - 1));
}

enum Mode : unsigned { dc, horizontal, vertical };

inline unsigned edge_sum(const uint8_t *edge, unsigned span) {
    unsigned sum = 0;
    for (unsigned i = 0; i < span; ++i)
        sum += edge[i];
    return sum;
}

inline void predict(uint8_t *dst, unsigned span, Mode mode,
                    const uint8_t *top, const uint8_t *left) {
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

inline int quantize(int value, int factor, unsigned shift) {
    const int level = round_shift(magnitude(value) * factor, shift);
    return level_bound(value < 0 ? -level : level);
}

// Reference search window for one macroblock (E3 six-tap halo):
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

// Lightweight zero-copy view into either a RefWindow or an L1 row reference strip.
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

template<typename T>
inline int six_tap_s(const T *p, int s) {
    return (int(p[0]) + int(p[s])) * 20
         - (int(p[-s]) + int(p[2 * s])) * 5
         + (int(p[-2 * s]) + int(p[3 * s]));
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
        for (int y = 0; y < 16; ++y) {
            const uint8_t *row = base + y * S;
            uint8_t *out = dst + y * 16;
            for (int x = 0; x < 16; ++x) out[x] = row[x];
        }
        return;
    }
    if (fy == 0) {
        if (fx == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *row = base + y * S;
                uint8_t *out = dst + y * 16;
                for (int x = 0; x < 16; ++x)
                    out[x] = clip_u8((six_tap_s(row + x, 1) + 16) >> 5);
            }
        } else {
            const int xoff = (fx == 3) ? 1 : 0;
            for (int y = 0; y < 16; ++y) {
                const uint8_t *row = base + y * S;
                uint8_t *out = dst + y * 16;
                for (int x = 0; x < 16; ++x) {
                    const int b = clip_u8((six_tap_s(row + x, 1) + 16) >> 5);
                    out[x] = uint8_t((int(row[x + xoff]) + b + 1) >> 1);
                }
            }
        }
        return;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *row = base + y * S;
                uint8_t *out = dst + y * 16;
                for (int x = 0; x < 16; ++x)
                    out[x] = clip_u8((six_tap_s(row + x, S) + 16) >> 5);
            }
        } else {
            const int yoff = (fy == 3) ? S : 0;
            for (int y = 0; y < 16; ++y) {
                const uint8_t *row = base + y * S;
                uint8_t *out = dst + y * 16;
                for (int x = 0; x < 16; ++x) {
                    const int h = clip_u8((six_tap_s(row + x, S) + 16) >> 5);
                    out[x] = uint8_t((int(row[x + yoff]) + h + 1) >> 1);
                }
            }
        }
        return;
    }

    if ((fx & 1) && (fy & 1)) {
        const int by_off = (fy == 3) ? S : 0;
        const int hx_off = (fx == 3) ? 1 : 0;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *row = base + y * S;
            const uint8_t *brow = row + by_off;
            uint8_t *out = dst + y * 16;
            for (int x = 0; x < 16; ++x) {
                const int b = clip_u8((six_tap_s(brow + x, 1) + 16) >> 5);
                const int h = clip_u8((six_tap_s(row + x + hx_off, S) + 16) >> 5);
                out[x] = uint8_t((b + h + 1) >> 1);
            }
        }
        return;
    }

    int16_t tmp[21][16];
    for (int r = 0; r < 21; ++r) {
        const uint8_t *row = base + (r - 2) * S;
        for (int x = 0; x < 16; ++x)
            tmp[r][x] = int16_t(six_tap_s(row + x, 1));
    }
    for (int y = 0; y < 16; ++y) {
        const int r = y + 2;
        uint8_t *out = dst + y * 16;
        const uint8_t *vrow = base + y * S + (fx == 3 ? 1 : 0);
        for (int x = 0; x < 16; ++x) {
            const int jsum = (int(tmp[r][x]) + int(tmp[r + 1][x])) * 20
                           - (int(tmp[r - 1][x]) + int(tmp[r + 2][x])) * 5
                           + (int(tmp[r - 2][x]) + int(tmp[r + 3][x]));
            const int j = clip_u8((jsum + 512) >> 10);
            if (fx == 2 && fy == 2) {
                out[x] = uint8_t(j);
            } else if (fx == 2) {
                const int b = clip_u8((int(tmp[r + (fy == 3)][x]) + 16) >> 5);
                out[x] = uint8_t((b + j + 1) >> 1);
            } else {
                const int h = clip_u8((six_tap_s(vrow + x, S) + 16) >> 5);
                out[x] = uint8_t((h + j + 1) >> 1);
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

inline void inter_predict_chroma(uint8_t *dst, const uint8_t *plane, int stride,
                                 int qmv_x, int qmv_y) {
    const int cx = floor_shift(qmv_x, 3);
    const int cy = floor_shift(qmv_y, 3);
    const unsigned fx = unsigned(qmv_x & 7);
    const unsigned fy = unsigned(qmv_y & 7);
    const uint8_t *base0 = plane + cy * stride + cx;
    if (fx == 0 && fy == 0) {
        for (int iy = 0; iy < 8; ++iy) {
            const uint8_t *r0 = base0 + iy * stride;
            uint8_t *out = dst + iy * 8;
            for (int ix = 0; ix < 8; ++ix) out[ix] = r0[ix];
        }
        return;
    }
    const unsigned w00 = (8 - fx) * (8 - fy);
    const unsigned w10 = fx * (8 - fy);
    const unsigned w01 = (8 - fx) * fy;
    const unsigned w11 = fx * fy;
    const uint8_t *base = plane + cy * stride + cx;
    for (int iy = 0; iy < 8; ++iy) {
        const uint8_t *r0 = base + iy * stride;
        const uint8_t *r1 = r0 + stride;
        uint8_t *out = dst + iy * 8;
        for (int ix = 0; ix < 8; ++ix) {
            const unsigned sum = w00 * r0[ix] + w10 * r0[ix + 1] +
                                 w01 * r1[ix] + w11 * r1[ix + 1] + 32;
            out[ix] = uint8_t(sum >> 6);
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

// ITU-T H.264 8.4.1.3.1 (median predictor) and 8.4.1.1 (P_Skip MV).
inline void predict_mvp(const MotionInfo *a, const MotionInfo *b,
                        const MotionInfo *c, const MotionInfo *d,
                        int &mvp_x, int &mvp_y, int &skip_x, int &skip_y) {
    const MotionInfo *c_eff = c ? c : d;
    if (!b && !c_eff) {
        mvp_x = (a && a->is_inter) ? a->mv_x : 0;
        mvp_y = (a && a->is_inter) ? a->mv_y : 0;
    } else {
        const int ia = (a && a->is_inter) ? 1 : 0;
        const int ib = (b && b->is_inter) ? 1 : 0;
        const int ic = (c_eff && c_eff->is_inter) ? 1 : 0;
        if (ia + ib + ic == 1) {
            const MotionInfo *only = ia ? a : ib ? b : c_eff;
            mvp_x = only->mv_x;
            mvp_y = only->mv_y;
        } else {
            const int ax = ia ? a->mv_x : 0, ay = ia ? a->mv_y : 0;
            const int bx = ib ? b->mv_x : 0, by = ib ? b->mv_y : 0;
            const int cx = ic ? c_eff->mv_x : 0, cy = ic ? c_eff->mv_y : 0;
            mvp_x = median3(ax, bx, cx);
            mvp_y = median3(ay, by, cy);
        }
    }
    const bool zero_skip = !a || !b ||
        (a->is_inter && a->mv_x == 0 && a->mv_y == 0) ||
        (b->is_inter && b->mv_x == 0 && b->mv_y == 0);
    skip_x = zero_skip ? 0 : mvp_x;
    skip_y = zero_skip ? 0 : mvp_y;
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
            const int qp = b < 16 ? luma_qp : uv_qp;
            const int power = 1 << (qp / 6);
            const unsigned start = b < 16 ? 0 : 1;
            if (start) out.ac[b][0] = 0;
            out.nz[b] = 0;
            for (unsigned i = start; i < 16; ++i) {
                const unsigned pos = coefficient_class(i);
                const int level = quantize(blocks[b][i], multiplier[qp % 6][pos], 15 + qp / 6);
                out.ac[b][i] = int16_t(level);
                out.nz[b] += level != 0;
                blocks[b][i] = level * inverse_multiplier[qp % 6][pos] * power;
            }
        }
    }

    void reconstruct(uint8_t *dst, int blocks[24][16], const uint8_t *pred) {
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

inline unsigned coeff_bit_estimate(const int16_t *c, unsigned start, unsigned end) {
    unsigned bits = 1, nz = 0;
    for (unsigned i = start; i < end; ++i) {
        const int a = magnitude(c[i]);
        if (a) {
            ++nz;
            bits += a == 1 ? 2u : 2u + 2u * (31u - unsigned(__builtin_clz(unsigned(a))));
        }
    }
    return nz ? bits + 2u : 1u;
}

inline unsigned estimate_bits(const Record &m, bool is_p) {
    if (m.mb_kind == mb_pskip)
        return 1;
    unsigned bits = 0;
    if (m.mb_kind == mb_p16) {
        bits += ue_bits(0) + se_bits(m.mvd_x) + se_bits(m.mvd_y);
        const unsigned cbp = unsigned(m.luma_cbp) + 16u * unsigned(m.chroma_cbp);
        bits += cbp == 0 ? 1u : (cbp == 47 ? 7u : 5u);
        if (cbp) {
            bits += 1;
            for (unsigned q = 0; q < 4; ++q) {
                if ((m.luma_cbp >> q) & 1) {
                    const unsigned qx = (q & 1) * 2, qy = (q >> 1) * 2;
                    for (unsigned sb = 0; sb < 4; ++sb)
                        bits += coeff_bit_estimate(m.ac[4 * (qy + (sb >> 1)) + qx + (sb & 1)], 0, 16);
                }
            }
            if (m.chroma_cbp) {
                bits += coeff_bit_estimate(m.dc[1], 0, 4);
                bits += coeff_bit_estimate(m.dc[2], 0, 4);
            }
            if (m.chroma_cbp == 2) {
                for (unsigned b = 16; b < 24; ++b)
                    bits += coeff_bit_estimate(m.ac[b], 1, 16);
            }
        }
        return bits;
    }
    const unsigned i16_type = 1 + m.luma_mode + 4 * m.chroma_cbp + 12 * (m.luma_cbp ? 1 : 0);
    bits += ue_bits(is_p ? 5 + i16_type : i16_type) + ue_bits(m.chroma_mode) + 1;
    bits += coeff_bit_estimate(m.dc[0], 0, 16);
    if (m.luma_cbp) {
        for (unsigned b = 0; b < 16; ++b)
            bits += coeff_bit_estimate(m.ac[b], 1, 16);
    }
    if (m.chroma_cbp) {
        bits += coeff_bit_estimate(m.dc[1], 0, 4);
        bits += coeff_bit_estimate(m.dc[2], 0, 4);
    }
    if (m.chroma_cbp == 2) {
        for (unsigned b = 16; b < 24; ++b)
            bits += coeff_bit_estimate(m.ac[b], 1, 16);
    }
    return bits;
}

// Fast branchless 4x-unrolled integer-pel 16x16 SAD with row-level early exit.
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

template<class Math>
inline Mode decide(Pixels &w, unsigned first, unsigned last, const Edges *above,
                   const Edges *left, Math &, unsigned *out_best_sad = nullptr) {
    unsigned best = 0xffffffffu;
    Mode winner = dc;
    for (unsigned i = dc; i <= vertical; ++i) {
        const Mode mode = Mode(i);
        if ((mode == horizontal && !left) || (mode == vertical && !above))
            continue;
        const unsigned start = pixel_offset(first);
        const unsigned end = last == 3 ? 384 : pixel_offset(last);
        for (unsigned p = first; p < last; ++p) {
            const unsigned offset = pixel_offset(p), edge = edge_offset(p), span = p ? 8 : 16;
            predict(w.candidate + offset, span, mode, above ? above->bottom + edge : nullptr,
                    left ? left->right + edge : nullptr);
        }
        const unsigned cost = fast_sad_u8(w.source + start, w.candidate + start, end - start);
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
inline void analyze_i16(Pixels &w, Record &out, const Edges *above, const Edges *left,
                        int qp, Math &math) {
    out.mb_kind = mb_i16;
    out.motion = {0, 0, 0, {0, 0, 0}};
    out.mvd_x = out.mvd_y = 0;
    out.luma_mode = uint8_t(2 - decide(w, 0, 1, above, left, math));
    out.chroma_mode = uint8_t(decide(w, 1, 3, above, left, math));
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
    math.reconstruct(out.pixels, w.blocks, w.prediction);
    store_edges(out);
}

template<class Math>
inline void encode_inter_candidate(Pixels &w, Record &out, const RefView &ref,
                                   int qmv_x, int qmv_y, int mvp_x, int mvp_y,
                                   int qp, Math &math, bool luma_precomputed = false) {
    out.mb_kind = mb_p16;
    out.motion = {int16_t(qmv_x), int16_t(qmv_y), 1, {0, 0, 0}};
    out.mvd_x = int16_t(qmv_x - mvp_x);
    out.mvd_y = int16_t(qmv_y - mvp_y);
    out.luma_mode = 0;
    out.chroma_mode = 0;
    if (!luma_precomputed)
        inter_predict_luma_qpel(w.prediction, ref, qmv_x, qmv_y);
    inter_predict_chroma(w.prediction + 256, ref.u, ref.uv_stride, qmv_x, qmv_y);
    inter_predict_chroma(w.prediction + 320, ref.v, ref.uv_stride, qmv_x, qmv_y);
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
            values[i] = out.dc[p][i] = int16_t(quantize(values[i], multiplier[uv_qp % 6][0], 16 + uv_qp / 6));
        hadamard(values, 2);
        for (unsigned i = 0; i < 4; ++i)
            w.blocks[offset + i][0] = floor_shift(values[i] * inv, 1);
    }
    math.scale_inter(out, w.blocks, qp, uv_qp);
    out.luma_cbp = 0;
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned qx = (q & 1) * 2, qy = (q >> 1) * 2;
        bool any = false;
        for (unsigned sb = 0; sb < 4; ++sb)
            any |= out.nz[4 * (qy + (sb >> 1)) + qx + (sb & 1)] != 0;
        if (any)
            out.luma_cbp |= uint8_t(1u << q);
    }
    out.chroma_cbp = 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (out.dc[p][i] && !out.chroma_cbp) out.chroma_cbp = 1;
            if (out.nz[block_offset(p) + i]) out.chroma_cbp = 2;
        }
    }
    if (out.luma_cbp == 0 && out.chroma_cbp == 0) {
        for (unsigned i = 0; i < 384; ++i)
            out.pixels[i] = w.prediction[i];
    } else {
        math.reconstruct(out.pixels, w.blocks, w.prediction);
    }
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

// E5-v2 fast 3-stage qpel motion search:
//   Stage 1: visited-skip step=1 integer diamond in [-16, +16] with branchless 4x-unrolled SAD
//   Stage 2+3: 8-dir fast bilinear screening + top-2 exact 6-tap verification (zero full hcache!)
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

    // 1. Horizontal unrounded 6-tap hraw for rows [hy_lo - 2 .. hy_hi + 3], cols [hx_lo .. hx_hi].
    for (int ry = hy_lo - 2; ry <= hy_hi + 3; ++ry) {
        const uint8_t *row = base + ry * S;
        int16_t *hdst = hc.hraw[ry + 3];
        for (int c = hx_lo; c <= hx_hi; ++c)
            hdst[c + 1] = int16_t(six_tap_s(row + c, 1));
    }
    // 2. Clipped horizontal half-pel H for rows [hy_lo .. h_r_hi], cols [hx_lo .. hx_hi].
    for (int r = hy_lo; r <= h_r_hi; ++r) {
        const int16_t *hsrc = hc.hraw[r + 3];
        uint8_t *Hdst = hc.H[r + 1];
        for (int c = hx_lo; c <= hx_hi; ++c)
            Hdst[c + 1] = clip_u8((int(hsrc[c + 1]) + 16) >> 5);
    }
    // 3. Clipped vertical half-pel V for rows [hy_lo .. hy_hi], cols [hx_lo .. vx_hi].
    for (int r = hy_lo; r <= hy_hi; ++r) {
        const uint8_t *row = base + r * S;
        uint8_t *Vdst = hc.V[r + 1];
        for (int c = hx_lo; c <= vx_hi; ++c)
            Vdst[c + 1] = clip_u8((six_tap_s(row + c, S) + 16) >> 5);
    }
    // 4. Clipped diagonal half-pel J for rows [hy_lo .. hy_hi], cols [hx_lo .. hx_hi].
    for (int r = hy_lo; r <= hy_hi; ++r) {
        const int16_t *r0 = hc.hraw[r + 1];
        const int16_t *r1 = hc.hraw[r + 2];
        const int16_t *r2 = hc.hraw[r + 3];
        const int16_t *r3 = hc.hraw[r + 4];
        const int16_t *r4 = hc.hraw[r + 5];
        const int16_t *r5 = hc.hraw[r + 6];
        uint8_t *Jdst = hc.J[r + 1];
        for (int c = hx_lo; c <= hx_hi; ++c) {
            const int ci = c + 1;
            const int jsum = (int(r2[ci]) + int(r3[ci])) * 20
                           - (int(r1[ci]) + int(r4[ci])) * 5
                           + (int(r0[ci]) + int(r5[ci]));
            Jdst[ci] = clip_u8((jsum + 512) >> 10);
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

inline unsigned sad_16x16_cached_bounded(const uint8_t *src, const HalfPelCache &hc,
                                         const RefView &ref, int ix0, int iy0,
                                         int qx, int qy, unsigned limit) {
    const QpelPlanes qp = resolve_qpel_planes(hc, ref, ix0, iy0, qx, qy);
    unsigned s = 0;
    if (!qp.b) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *pa = qp.a + y * qp.sa;
            for (int x = 0; x < 16; x += 4) {
                s += abs_diff_u8(sr[x + 0], pa[x + 0]) + abs_diff_u8(sr[x + 1], pa[x + 1]) +
                     abs_diff_u8(sr[x + 2], pa[x + 2]) + abs_diff_u8(sr[x + 3], pa[x + 3]);
            }
            if (s >= limit) return s;
        }
    } else {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src + y * 16;
            const uint8_t *pa = qp.a + y * qp.sa;
            const uint8_t *pb = qp.b + y * qp.sb;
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

template<class Math>
inline void search_qpel_mv(Pixels &w, const RefView &ref, int mvp_x, int mvp_y,
                           int qp, Math &, int &best_qx, int &best_qy,
                           unsigned *out_best_sad = nullptr) {
    const unsigned mv_weight = 1u << unsigned(maximum(qp - 12, 0) / 12);
    auto eval_int = [&](int ix, int iy, unsigned cap_cost) -> MvScore {
        const int qx = 4 * ix, qy = 4 * iy;
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_16x16_int_bounded(w.source, ref, ix, iy, lim) : 1u;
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
    auto eval_cached = [&](int qx, int qy, unsigned cap_cost) -> MvScore {
        const int mdx = qx - mvp_x, mdy = qy - mvp_y;
        const unsigned pen = mv_weight * (se_bits(mdx) + se_bits(mdy));
        const unsigned lim = (cap_cost >= pen) ? (cap_cost - pen + 1u) : 0u;
        const unsigned s = lim ? sad_16x16_cached_bounded(w.source, w.hcache, ref, ix0, iy0, qx, qy, lim) : 1u;
        return {s + pen, unsigned(magnitude(mdx) + magnitude(mdy)), qy, qx};
    };
    for (int step = 2; step >= 1; --step) {
        const int cx = best.qx, cy = best.qy;
        MvScore next = best;
        for (int d = 0; d < 8; ++d) {
            const int nx = cx + step * off8_x[d], ny = cy + step * off8_y[d];
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const MvScore cand = eval_cached(nx, ny, next.cost);
            if (better_mv(cand, next)) next = cand;
        }
        best = next;
    }

    best_qx = best.qx; best_qy = best.qy;
    copy_luma_from_cache(w.prediction, w.hcache, ref, ix0, iy0, best_qx, best_qy);
    if (out_best_sad) {
        const unsigned pen = mv_weight * (se_bits(best_qx - mvp_x) + se_bits(best_qy - mvp_y));
        *out_best_sad = best.cost > pen ? (best.cost - pen) : 0u;
    }
}

template<class Math>
inline void analyze_p(Pixels &w, Record &out, const RefView &ref,
                      const Edges *above, const Edges *left,
                      const MotionInfo *mv_a, const MotionInfo *mv_b,
                      const MotionInfo *mv_c, const MotionInfo *mv_d,
                      int qp, Math &math) {
    int mvp_x = 0, mvp_y = 0, skip_x = 0, skip_y = 0;
    predict_mvp(mv_a, mv_b, mv_c, mv_d, mvp_x, mvp_y, skip_x, skip_y);
    const unsigned lambda = 1u << unsigned(maximum(qp - 12, 0) / 6);

    if (skip_x >= -64 && skip_x <= 64 && skip_y >= -64 && skip_y <= 64) {
        uint8_t sp[384];
        inter_predict_luma_qpel(sp, ref, skip_x, skip_y);
        const unsigned y_sse = fast_sse_u8(w.source, sp, 256);
        if (y_sse <= lambda * 200u) {
            inter_predict_chroma(sp + 256, ref.u, ref.uv_stride, skip_x, skip_y);
            inter_predict_chroma(sp + 320, ref.v, ref.uv_stride, skip_x, skip_y);
            const unsigned tot_sse = y_sse + fast_sse_u8(w.source + 256, sp + 256, 128);
            if (tot_sse <= lambda * 260u) {
                out.mb_kind = mb_pskip;
                out.motion = {int16_t(skip_x), int16_t(skip_y), 1, {0, 0, 0}};
                out.mvd_x = out.mvd_y = 0;
                out.luma_cbp = 0; out.chroma_cbp = 0;
                for (unsigned b = 0; b < 24; ++b) out.nz[b] = 0;
                for (unsigned i = 0; i < 384; ++i) out.pixels[i] = sp[i];
                store_edges(out);
                return;
            }
        }
    }

    int best_qx = 0, best_qy = 0;
    unsigned inter_sad_y = 0;
    search_qpel_mv(w, ref, mvp_x, mvp_y, qp, math, best_qx, best_qy, &inter_sad_y);

    // Candidate 1: P_L0_16x16 with quarter-pel MV (luma already in w.prediction!)
    encode_inter_candidate(w, out, ref, best_qx, best_qy, mvp_x, mvp_y, qp, math, true);
    unsigned best_rd = fast_sse_u8(w.source, out.pixels, 384) + lambda * estimate_bits(out, true);

    // Candidate 2: Implicit P_Skip with luma-first early reject before chroma prediction
    bool skip_ok = false;
    uint8_t skip_pixels[384];
    unsigned rd_skip = 0xffffffffu;
    if (best_qx == skip_x && best_qy == skip_y) {
        if (out.luma_cbp == 0 && out.chroma_cbp == 0) {
            skip_ok = true;
            for (unsigned i = 0; i < 384; ++i) skip_pixels[i] = out.pixels[i];
            rd_skip = fast_sse_u8(w.source, skip_pixels, 384) + lambda;
        }
    } else if (skip_x >= -64 && skip_x <= 64 && skip_y >= -64 && skip_y <= 64) {
        inter_predict_luma_qpel(skip_pixels, ref, skip_x, skip_y);
        const unsigned y_sse = fast_sse_u8(w.source, skip_pixels, 256);
        if (y_sse + lambda <= best_rd) {
            inter_predict_chroma(skip_pixels + 256, ref.u, ref.uv_stride, skip_x, skip_y);
            inter_predict_chroma(skip_pixels + 320, ref.v, ref.uv_stride, skip_x, skip_y);
            const unsigned pre_rd = y_sse + fast_sse_u8(w.source + 256, skip_pixels + 256, 128) + lambda;
            if (pre_rd <= best_rd) {
                for (unsigned i = 0; i < 256; ++i) w.prediction[i] = skip_pixels[i];
                Record tmp{};
                encode_inter_candidate(w, tmp, ref, skip_x, skip_y, mvp_x, mvp_y, qp, math, true);
                if (tmp.luma_cbp == 0 && tmp.chroma_cbp == 0) {
                    skip_ok = true;
                    rd_skip = pre_rd;
                }
            }
        }
    }
    if (skip_ok && rd_skip <= best_rd) {
        best_rd = rd_skip;
        out.mb_kind = mb_pskip;
        out.motion = {int16_t(skip_x), int16_t(skip_y), 1, {0, 0, 0}};
        out.mvd_x = out.mvd_y = 0;
        out.luma_cbp = 0;
        out.chroma_cbp = 0;
        for (unsigned b = 0; b < 24; ++b) out.nz[b] = 0;
        for (unsigned i = 0; i < 384; ++i) out.pixels[i] = skip_pixels[i];
    }

    // Candidate 3: Intra_16x16 fallback (skipped on P_Skip; luma SAD gated)
    if (out.mb_kind != mb_pskip && inter_sad_y > 256u) {
        unsigned intra_sad_y = 0;
        const Mode lmode = decide(w, 0, 1, above, left, math, &intra_sad_y);
        if (intra_sad_y * 4u < inter_sad_y * 5u) {
            Record intra{};
            intra.mb_kind = mb_i16;
            intra.motion = {0, 0, 0, {0, 0, 0}};
            intra.mvd_x = intra.mvd_y = 0;
            intra.luma_mode = uint8_t(2 - lmode);
            intra.chroma_mode = uint8_t(decide(w, 1, 3, above, left, math));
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
            math.reconstruct(intra.pixels, w.blocks, w.prediction);
            store_edges(intra);
            const unsigned rd_intra = fast_sse_u8(w.source, intra.pixels, 384) + lambda * estimate_bits(intra, true);
            if (rd_intra < best_rd) {
                out = intra;
                return;
            }
        }
    }
    store_edges(out);
}

template<class Math>
inline void analyze_p(Pixels &w, Record &out, const RefWindow &ref,
                      const Edges *above, const Edges *left,
                      const MotionInfo *mv_a, const MotionInfo *mv_b,
                      const MotionInfo *mv_c, const MotionInfo *mv_d,
                      int qp, Math &math) {
    analyze_p(w, out, make_ref_view(ref), above, left, mv_a, mv_b, mv_c, mv_d, qp, math);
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
    return {
        r.motion.mv_x,
        r.motion.mv_y,
        uint8_t(r.mb_kind == mb_i16 ? 1 : 0),
        uint8_t(nz_mask & 0xffu),
        uint8_t(nz_mask >> 8),
        0,
    };
}

}  // namespace h264enc
