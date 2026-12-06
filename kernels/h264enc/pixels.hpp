// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#pragma once
#include "encoder.hpp"

namespace h264enc {

inline int minimum(int a, int b) { return a < b ? a : b; }
inline int maximum(int a, int b) { return a > b ? a : b; }
inline int magnitude(int x) { return x < 0 ? -x : x; }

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
    // The largest signed magnitude that always fits the Baseline level prefix.
    return minimum(2063, maximum(-2063, level));
}

inline int quantize(int value, int factor, unsigned shift) {
    const int level = round_shift(magnitude(value) * factor, shift);
    return level_bound(value < 0 ? -level : level);
}

struct ScalarMath {
    unsigned sad(const uint8_t *src, const uint8_t *pred, unsigned n) {
        unsigned sum = 0;
        for (unsigned i = 0; i < n; ++i)
            sum += magnitude(int(src[i]) - pred[i]);
        return sum;
    }

    void transform(int blocks[24][16], const uint8_t *src, const uint8_t *pred) {
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned span = p ? 8 : 16, offset = pixel_offset(p);
            for (unsigned y = 0; y < span; ++y) {
                for (unsigned x = 0; x < span; ++x) {
                    const unsigned b = block_offset(p) + (y / 4) * (span / 4) + x / 4;
                    const unsigned i = offset + y * span + x;
                    blocks[b][4 * (y % 4) + x % 4] = int(src[i]) - pred[i];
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
                    dst[i] = uint8_t(minimum(255, maximum(0, pred[i] + delta)));
                }
            }
        }
    }
};

struct Pixels {
    uint8_t source[384], prediction[384], candidate[384];
    int blocks[24][16];
};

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
    out.luma_mode = 2 - decide(w, 0, 1, above, left, math);
    out.chroma_mode = decide(w, 1, 3, above, left, math);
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
    out.luma_ac = 0;
    out.chroma_cbp = 0;
    for (unsigned i = 0; i < 16; ++i)
        out.luma_ac |= out.nz[i] != 0;
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            if (out.dc[p][i] && !out.chroma_cbp) out.chroma_cbp = 1;
            if (out.nz[block_offset(p) + i]) out.chroma_cbp = 2;
        }
    }
    math.reconstruct(out.pixels, w.blocks, w.prediction);
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned span = p ? 8 : 16, off = pixel_offset(p), edge = edge_offset(p);
        for (unsigned i = 0; i < span; ++i) {
            out.edge.bottom[edge + i] = out.pixels[off + (span - 1) * span + i];
            out.edge.right[edge + i] = out.pixels[off + i * span + span - 1];
        }
    }
}

}  // namespace h264enc
