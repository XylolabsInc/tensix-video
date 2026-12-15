// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "encoder.hpp"

namespace h264enc {

inline int minimum(int a, int b) { return a < b ? a : b; }
inline int maximum(int a, int b) { return a > b ? a : b; }
inline int magnitude(int x) { return x < 0 ? -x : x; }
inline int clamp_int(int x, int lo, int hi) { return minimum(hi, maximum(lo, x)); }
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

constexpr unsigned ref_luma_span = 48;
constexpr unsigned ref_chroma_span = 25;
constexpr int search_range = 16;

struct RefWindow {
    uint8_t y[ref_luma_span * ref_luma_span];
    uint8_t u[ref_chroma_span * ref_chroma_span];
    uint8_t v[ref_chroma_span * ref_chroma_span];
};

struct Vec {
    int16_t x, y;
};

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

inline Vec predict_mv(const Neighbor *a, const Neighbor *b, const Neighbor *c) {
    const Neighbor *n[3]{a, b, c};
    Vec v[3]{};
    int r[3]{-1, -1, -1};
    unsigned matches = 0, match = 0;
    for (unsigned i = 0; i < 3; ++i) {
        r[i] = n[i] ? n[i]->motion.ref : -1;
        v[i] = r[i] >= 0 ? Vec{n[i]->motion.mv_x, n[i]->motion.mv_y} : Vec{0, 0};
        if (r[i] == 0) {
            ++matches;
            match = i;
        }
    }
    if (!b && !c)
        return v[0];
    if (matches == 1)
        return v[match];
    return {int16_t(median3(v[0].x, v[1].x, v[2].x)),
            int16_t(median3(v[0].y, v[1].y, v[2].y))};
}

inline Vec predict_skip_mv(const Neighbor *a, const Neighbor *b, Vec mvp) {
    const bool zero = !a || !b ||
        (a->motion.ref == 0 && !a->motion.mv_x && !a->motion.mv_y) ||
        (b->motion.ref == 0 && !b->motion.mv_x && !b->motion.mv_y);
    return zero ? Vec{0, 0} : mvp;
}

inline void predict_inter(uint8_t *dst, const RefWindow &ref, int mvx, int mvy) {
    const int dx = floor_shift(mvx, 2), dy = floor_shift(mvy, 2);
    const unsigned lx = unsigned(dx + search_range), ly = unsigned(dy + search_range);
    for (unsigned y = 0; y < 16; ++y)
        for (unsigned x = 0; x < 16; ++x)
            dst[16 * y + x] = ref.y[(ly + y) * ref_luma_span + lx + x];
    const int ix = floor_shift(mvx, 3), iy = floor_shift(mvy, 3);
    const unsigned fx = unsigned(mvx - 8 * ix), fy = unsigned(mvy - 8 * iy);
    const unsigned w00 = (8 - fx) * (8 - fy), w10 = fx * (8 - fy);
    const unsigned w01 = (8 - fx) * fy, w11 = fx * fy;
    const uint8_t *planes[2]{ref.u, ref.v};
    for (unsigned p = 0; p < 2; ++p) {
        uint8_t *out = dst + pixel_offset(p + 1);
        const uint8_t *src = planes[p];
        const unsigned cx = unsigned(ix + 8), cy = unsigned(iy + 8);
        for (unsigned y = 0; y < 8; ++y) {
            const unsigned r0 = (cy + y) * ref_chroma_span + cx;
            const unsigned r1 = r0 + ref_chroma_span;
            for (unsigned x = 0; x < 8; ++x) {
                const unsigned sum = w00 * src[r0 + x] + w10 * src[r0 + x + 1] +
                                     w01 * src[r1 + x] + w11 * src[r1 + x + 1];
                out[8 * y + x] = uint8_t((sum + 32) >> 6);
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
    // The largest signed magnitude that always fits the Baseline level prefix.
    return minimum(2063, maximum(-2063, level));
}

inline int quantize(int value, int factor, unsigned shift) {
    const int level = round_shift(magnitude(value) * factor, shift);
    return level_bound(value < 0 ? -level : level);
}

inline unsigned sse384(const uint8_t *a, const uint8_t *b) {
    unsigned sum = 0;
    for (unsigned i = 0; i < 384; ++i) {
        const int d = int(a[i]) - int(b[i]);
        sum += unsigned(d * d);
    }
    return sum;
}

inline unsigned estimate_block_bits(const int16_t *coeffs, unsigned length) {
    unsigned count = 0, last = 0;
    for (unsigned k = 0; k < length; ++k) {
        const int v = coeffs[length == 4 ? k : zigzag[k + (length == 15)]];
        if (v) {
            ++count;
            last = k;
        }
    }
    if (!count)
        return 1;
    unsigned trailing = 0, seen = 0, level_bits = 0;
    for (unsigned k = last + 1; k; --k) {
        const int v = coeffs[length == 4 ? (k - 1) : zigzag[(k - 1) + (length == 15)]];
        if (!v)
            continue;
        if (seen == trailing && trailing < 3 && (v == 1 || v == -1)) {
            ++trailing;
            ++level_bits;
        } else {
            level_bits += se_bits(v);
        }
        ++seen;
    }
    const unsigned zeros = last + 1 - count;
    return 2 + count + level_bits + (count < length ? (zeros ? 2 + (zeros > 1) : 1) : 0) + zeros;
}

inline unsigned estimate_cbp_bits(unsigned luma_cbp, unsigned chroma_cbp) {
    if (!luma_cbp && !chroma_cbp) return 1;
    if (!luma_cbp) return chroma_cbp == 1 ? 3 : 5;
    if (luma_cbp == 15) return chroma_cbp == 1 ? 9 : 7;
    return chroma_cbp ? 9 : 5;
}

inline unsigned estimate_intra_bits(const Record &m, bool p_slice) {
    const unsigned luma_ac = m.luma_cbp != 0;
    unsigned bits = ue_bits((p_slice ? 6u : 1u) + m.luma_mode + 4 * m.chroma_cbp + 12 * luma_ac)
                  + ue_bits(m.chroma_mode) + 1;
    bits += estimate_block_bits(m.dc[0], 16);
    if (luma_ac) {
        for (unsigned i = 0; i < 16; ++i)
            bits += estimate_block_bits(m.ac[i], 15);
    }
    if (m.chroma_cbp) {
        for (unsigned p = 1; p < 3; ++p)
            bits += estimate_block_bits(m.dc[p], 4);
    }
    if (m.chroma_cbp == 2) {
        for (unsigned p = 1; p < 3; ++p)
            for (unsigned i = 0; i < 4; ++i)
                bits += estimate_block_bits(m.ac[block_offset(p) + i], 15);
    }
    return bits;
}

inline unsigned estimate_inter_bits(const Record &m) {
    unsigned bits = 1 + se_bits(m.mvd_x) + se_bits(m.mvd_y) + estimate_cbp_bits(m.luma_cbp, m.chroma_cbp);
    if (!m.luma_cbp && !m.chroma_cbp)
        return bits;
    bits += 1;  // mb_qp_delta
    for (unsigned group = 0; group < 4; ++group) {
        if (!(m.luma_cbp & (1u << group)))
            continue;
        const unsigned gx = 2 * (group & 1), gy = 2 * (group >> 1);
        for (unsigned j = 0; j < 4; ++j)
            bits += estimate_block_bits(m.ac[4 * (gy + (j >> 1)) + gx + (j & 1)], 16);
    }
    if (m.chroma_cbp) {
        for (unsigned p = 1; p < 3; ++p)
            bits += estimate_block_bits(m.dc[p], 4);
    }
    if (m.chroma_cbp == 2) {
        for (unsigned p = 1; p < 3; ++p)
            for (unsigned i = 0; i < 4; ++i)
                bits += estimate_block_bits(m.ac[block_offset(p) + i], 15);
    }
    return bits;
}

struct ScalarMath {
    unsigned sad(const uint8_t *src, const uint8_t *pred, unsigned n) {
        unsigned sum = 0;
        for (unsigned i = 0; i < n; ++i)
            sum += unsigned(magnitude(int(src[i]) - int(pred[i])));
        return sum;
    }

    void sad_window(const uint8_t *src, const uint8_t *ref_y,
                    const int *dx, const int *dy, unsigned count, unsigned *out) {
        for (unsigned k = 0; k < count; ++k) {
            unsigned sum = 0;
            const unsigned ox = unsigned(dx[k] + search_range);
            const unsigned oy = unsigned(dy[k] + search_range);
            for (unsigned y = 0; y < 16; ++y) {
                const uint8_t *r = ref_y + (oy + y) * ref_luma_span + ox;
                const uint8_t *s = src + 16 * y;
                for (unsigned x = 0; x < 16; ++x)
                    sum += unsigned(magnitude(int(s[x]) - int(r[x])));
            }
            out[k] = sum;
        }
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

    void scale_ac(Record &out, int blocks[24][16], int luma_qp, int uv_qp, bool inter = false) {
        for (unsigned b = 0; b < 24; ++b) {
            const int qp = b < 16 ? luma_qp : uv_qp;
            const int power = 1 << (qp / 6);
            const unsigned first = (inter && b < 16) ? 0u : 1u;
            out.ac[b][0] = 0;
            out.info.nz[b] = 0;
            for (unsigned i = first; i < 16; ++i) {
                const unsigned pos = coefficient_class(i);
                const int level = quantize(blocks[b][i], multiplier[qp % 6][pos], 15 + qp / 6);
                out.ac[b][i] = int16_t(level);
                out.info.nz[b] += level != 0;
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

struct Pixels {
    uint8_t source[384], prediction[384], candidate[384];
    int blocks[24][16];
};

inline void copy_edges(Record &out) {
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned span = p ? 8 : 16, off = pixel_offset(p), edge = edge_offset(p);
        for (unsigned i = 0; i < span; ++i) {
            out.info.edge.bottom[edge + i] = out.pixels[off + (span - 1) * span + i];
            out.info.edge.right[edge + i] = out.pixels[off + i * span + span - 1];
        }
    }
}

template<class Math>
inline Mode decide(Pixels &w, unsigned first, unsigned last, const Edges *above,
                   const Edges *left, Math &math) {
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
        const unsigned cost = math.sad(w.source + start, w.candidate + start, end - start);
        if (cost < best) {
            best = cost;
            winner = mode;
            for (unsigned i = start; i < end; ++i)
                w.prediction[i] = w.candidate[i];
        }
    }
    return winner;
}

template<class Math>
inline void analyze(Pixels &w, Record &out, const Edges *above, const Edges *left,
                    int qp, Math &math) {
    out.info.motion = {0, 0, -1, mb_intra};
    out.mvd_x = 0;
    out.mvd_y = 0;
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
    math.scale_ac(out, w.blocks, qp, uv_qp, false);
    unsigned luma_ac = 0;
    out.chroma_cbp = 0;
    for (unsigned i = 0; i < 16; ++i)
        luma_ac |= out.info.nz[i] != 0;
    out.luma_cbp = luma_ac ? 15 : 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (out.dc[p][i] && !out.chroma_cbp) out.chroma_cbp = 1;
            if (out.info.nz[block_offset(p) + i]) out.chroma_cbp = 2;
        }
    }
    math.reconstruct(out.pixels, w.blocks, w.prediction);
    copy_edges(out);
}

struct MotionCandidate {
    int dx, dy;
    unsigned cost, mvd_bits, mvd_l1;
};

inline bool better_mv(const MotionCandidate &a, const MotionCandidate &b) {
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.mvd_bits != b.mvd_bits) return a.mvd_bits < b.mvd_bits;
    if (a.mvd_l1 != b.mvd_l1) return a.mvd_l1 < b.mvd_l1;
    const int ay = magnitude(a.dy), by = magnitude(b.dy);
    if (ay != by) return ay < by;
    if (a.dy != b.dy) return a.dy < b.dy;
    const int ax = magnitude(a.dx), bx = magnitude(b.dx);
    if (ax != bx) return ax < bx;
    return a.dx < b.dx;
}

inline MotionCandidate score_mv(int dx, int dy, unsigned sad, Vec mvp, unsigned weight) {
    const int mx = 4 * dx - int(mvp.x), my = 4 * dy - int(mvp.y);
    const unsigned mbits = se_bits(mx) + se_bits(my);
    const unsigned ml1 = unsigned(magnitude(mx) + magnitude(my));
    return {dx, dy, sad + weight * mbits, mbits, ml1};
}

template<class Math>
inline Vec search_mv(const uint8_t *source, const RefWindow &ref, Vec mvp,
                     unsigned weight, Math &math) {
    const int px = clamp_int(round_shift(mvp.x, 2), -search_range, search_range);
    const int py = clamp_int(round_shift(mvp.y, 2), -search_range, search_range);
    int sx[4]{0, px, 0, 0}, sy[4]{0, py, 0, 0};
    unsigned sads[4]{};
    const unsigned init_count = (px || py) ? 2u : 1u;
    math.sad_window(source, ref.y, sx, sy, init_count, sads);
    MotionCandidate best = score_mv(0, 0, sads[0], mvp, weight);
    if (init_count == 2) {
        const MotionCandidate pred = score_mv(px, py, sads[1], mvp, weight);
        if (better_mv(pred, best))
            best = pred;
    }
    constexpr int offsets[4][2]{{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
    for (;;) {
        int nx[4]{}, ny[4]{};
        unsigned count = 0;
        for (unsigned k = 0; k < 4; ++k) {
            const int cx = best.dx + offsets[k][0];
            const int cy = best.dy + offsets[k][1];
            if (cx >= -search_range && cx <= search_range &&
                cy >= -search_range && cy <= search_range) {
                nx[count] = cx;
                ny[count] = cy;
                ++count;
            }
        }
        math.sad_window(source, ref.y, nx, ny, count, sads);
        MotionCandidate step = best;
        bool improved = false;
        for (unsigned k = 0; k < count; ++k) {
            const MotionCandidate cand = score_mv(nx[k], ny[k], sads[k], mvp, weight);
            if (cand.cost < best.cost && (!improved || better_mv(cand, step))) {
                step = cand;
                improved = true;
            }
        }
        if (!improved)
            break;
        best = step;
    }
    return {int16_t(4 * best.dx), int16_t(4 * best.dy)};
}

template<class Math>
inline void quantize_inter(Pixels &w, Record &out, const uint8_t *pred, int qp,
                           bool reconstruct_pixels, Math &math) {
    math.transform(w.blocks, w.source, pred);
    const int uv_qp = chroma_qp(qp);
    for (unsigned i = 0; i < 16; ++i)
        out.dc[0][i] = 0;
    for (unsigned p = 1; p < 3; ++p) {
        const unsigned offset = block_offset(p);
        const int inv = inverse_multiplier[uv_qp % 6][0] * (1 << (uv_qp / 6));
        int values[4];
        for (unsigned i = 0; i < 4; ++i)
            values[i] = w.blocks[offset + i][0];
        hadamard(values, 2);
        for (unsigned i = 0; i < 4; ++i)
            values[i] = out.dc[p][i] = int16_t(quantize(values[i], multiplier[uv_qp % 6][0], 16 + uv_qp / 6));
        if (reconstruct_pixels) {
            hadamard(values, 2);
            for (unsigned i = 0; i < 4; ++i)
                w.blocks[offset + i][0] = floor_shift(values[i] * inv, 1);
        }
    }
    math.scale_ac(out, w.blocks, qp, uv_qp, true);
    out.luma_cbp = 0;
    for (unsigned group = 0; group < 4; ++group) {
        const unsigned gx = 2 * (group & 1), gy = 2 * (group >> 1);
        unsigned any = 0;
        for (unsigned j = 0; j < 4; ++j)
            any |= out.info.nz[4 * (gy + (j >> 1)) + gx + (j & 1)];
        if (any)
            out.luma_cbp |= uint8_t(1u << group);
    }
    out.chroma_cbp = 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (out.dc[p][i] && !out.chroma_cbp) out.chroma_cbp = 1;
            if (out.info.nz[block_offset(p) + i]) out.chroma_cbp = 2;
        }
    }
    if (reconstruct_pixels) {
        math.reconstruct(out.pixels, w.blocks, pred);
        copy_edges(out);
    }
}

inline void make_skip(Record &out, Vec mv, const uint8_t *pred) {
    out.info.motion = {mv.x, mv.y, 0, mb_skip};
    for (unsigned b = 0; b < 24; ++b) {
        out.info.nz[b] = 0;
        for (unsigned i = 0; i < 16; ++i)
            out.ac[b][i] = 0;
    }
    for (unsigned p = 0; p < 3; ++p)
        for (unsigned i = 0; i < 16; ++i)
            out.dc[p][i] = 0;
    for (unsigned i = 0; i < 384; ++i)
        out.pixels[i] = pred[i];
    out.mvd_x = 0;
    out.mvd_y = 0;
    out.luma_mode = 0;
    out.chroma_mode = 0;
    out.luma_cbp = 0;
    out.chroma_cbp = 0;
    copy_edges(out);
}

template<class Math>
inline void analyze_p(Pixels &w, const RefWindow &ref, Record &out, Record &alt,
                      const Neighbor *above, const Neighbor *left,
                      const Neighbor *above_right, const Neighbor *above_left,
                      int qp, Math &math) {
    const Neighbor *c = above_right ? above_right : above_left;
    const Vec mvp = predict_mv(left, above, c);
    const Vec skip_mv = predict_skip_mv(left, above, mvp);
    const unsigned lambda = 1u << (maximum(qp - 12, 0) / 6);
    const Vec best_mv = search_mv(w.source, ref, mvp, lambda, math);

    predict_inter(w.prediction, ref, best_mv.x, best_mv.y);
    quantize_inter(w, out, w.prediction, qp, true, math);
    out.info.motion = {best_mv.x, best_mv.y, 0, mb_inter};
    out.mvd_x = int16_t(best_mv.x - mvp.x);
    out.mvd_y = int16_t(best_mv.y - mvp.y);
    out.luma_mode = 0;
    out.chroma_mode = 0;
    unsigned best_cost = sse384(w.source, out.pixels) + lambda * estimate_inter_bits(out);

    bool skip_ok = false;
    if (skip_mv.x == best_mv.x && skip_mv.y == best_mv.y) {
        skip_ok = !out.luma_cbp && !out.chroma_cbp;
        if (skip_ok) {
            for (unsigned i = 0; i < 384; ++i)
                w.candidate[i] = out.pixels[i];
        }
    } else {
        predict_inter(w.candidate, ref, skip_mv.x, skip_mv.y);
        quantize_inter(w, alt, w.candidate, qp, false, math);
        skip_ok = !alt.luma_cbp && !alt.chroma_cbp;
    }
    if (skip_ok) {
        const unsigned skip_cost = sse384(w.source, w.candidate) + lambda;
        if (skip_cost <= best_cost) {
            make_skip(out, skip_mv, w.candidate);
            best_cost = skip_cost;
        }
    }

    analyze(w, alt, above ? &above->edge : nullptr, left ? &left->edge : nullptr, qp, math);
    const unsigned intra_cost = sse384(w.source, alt.pixels) + lambda * estimate_intra_bits(alt, true);
    if (intra_cost < best_cost)
        out = alt;
}

}  // namespace h264enc
