// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "itx.h"
#include "bits.h"

/* Section 7.13. Coefficients entering each Main 8-bit transform are 16-bit. */
static const uint16_t cos_quarter[65] = {
    4096,4095,4091,4085,4076,4065,4052,4036,4017,3996,3973,3948,3920,3889,3857,3822,
    3784,3745,3703,3659,3612,3564,3513,3461,3406,3349,3290,3229,3166,3102,3035,2967,
    2896,2824,2751,2675,2598,2520,2440,2359,2276,2191,2106,2019,1931,1842,1751,1660,
    1567,1474,1380,1285,1189,1092,995,897,799,700,601,501,401,301,201,101,0
};

static inline int32_t bias_shift32(int32_t value, unsigned shift) {
    if (!shift) return value;
    return (value + (1 << (shift - 1))) >> shift;
}

static inline int32_t floor_shift(int32_t value, unsigned shift) {
    return value >> shift;
}

static inline int32_t clip16(int32_t value) {
    return value < -32768 ? -32768 : value > 32767 ? 32767 : value;
}

static inline uint8_t clip8(int32_t value) {
    return (uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value);
}

static unsigned reverse(unsigned n, unsigned value) {
    unsigned reversed = 0;
    for (unsigned i = 0; i < n; ++i) {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    return reversed;
}

static inline int32_t cos128(int angle) {
    unsigned index = (unsigned)angle & 255;
    int sign = 1;
    if (index > 128) index = 256 - index;
    if (index > 64) {
        index = 128 - index;
        sign = -1;
    }
    return sign * (int32_t)cos_quarter[index];
}

static inline void rotate(int32_t *t, unsigned a, unsigned b, int angle, unsigned swap) {
    int32_t u = t[a], v = t[b], c = cos128(angle), s = cos128(angle - 64);
    int32_t x = bias_shift32(u * c - v * s, 12);
    int32_t y = bias_shift32(u * s + v * c, 12);
    t[a] = swap ? y : x;
    t[b] = swap ? x : y;
}

static inline void butterfly(int32_t *t, unsigned a, unsigned b, unsigned swap) {
    int32_t x = t[a], y = t[b];
    t[swap ? b : a] = clip16(x + y);
    t[swap ? a : b] = clip16(swap ? y - x : x - y);
}

static inline void dct4(int32_t *t) {
    int32_t a0 = t[0], a1 = t[2], a2 = t[1], a3 = t[3];
    int32_t b0 = bias_shift32((a0 + a1) * 2896, 12);
    int32_t b1 = bias_shift32((a0 - a1) * 2896, 12);
    int32_t b2 = bias_shift32(a2 * 1567 - a3 * 3784, 12);
    int32_t b3 = bias_shift32(a2 * 3784 + a3 * 1567, 12);
    t[0] = clip16(b0 + b3);
    t[3] = clip16(b0 - b3);
    t[1] = clip16(b1 + b2);
    t[2] = clip16(b1 - b2);
}

static inline void dct8(int32_t *t) {
    int32_t a0 = t[0], a1 = t[4], a2 = t[2], a3 = t[6];
    int32_t a4 = t[1], a5 = t[5], a6 = t[3], a7 = t[7];
    /* Stage 1: rotate(4,7,56,0) [c=799,s=4017], rotate(5,6,24,0) [c=3406,s=2276] */
    int32_t r4 = bias_shift32(a4 * 799 - a7 * 4017, 12);
    int32_t r7 = bias_shift32(a4 * 4017 + a7 * 799, 12);
    int32_t r5 = bias_shift32(a5 * 3406 - a6 * 2276, 12);
    int32_t r6 = bias_shift32(a5 * 2276 + a6 * 3406, 12);
    /* Stage 2: rotate(0,1,32,1), rotate(2,3,48,0), butterfly(4,5,0), butterfly(6,7,1) */
    int32_t b0 = bias_shift32((a0 + a1) * 2896, 12);
    int32_t b1 = bias_shift32((a0 - a1) * 2896, 12);
    int32_t b2 = bias_shift32(a2 * 1567 - a3 * 3784, 12);
    int32_t b3 = bias_shift32(a2 * 3784 + a3 * 1567, 12);
    int32_t b4 = clip16(r4 + r5), b5 = clip16(r4 - r5);
    int32_t b7 = clip16(r6 + r7), b6 = clip16(r7 - r6);
    /* Stage 3: butterfly(0,3,0), butterfly(1,2,0), rotate(6,5,32,1) */
    int32_t c0 = clip16(b0 + b3), c3 = clip16(b0 - b3);
    int32_t c1 = clip16(b1 + b2), c2 = clip16(b1 - b2);
    int32_t c6 = bias_shift32((b6 + b5) * 2896, 12);
    int32_t c5 = bias_shift32((b6 - b5) * 2896, 12);
    /* Stage 4: butterfly(0,7), (1,6), (2,5), (3,4) */
    t[0] = clip16(c0 + b7); t[7] = clip16(c0 - b7);
    t[1] = clip16(c1 + c6); t[6] = clip16(c1 - c6);
    t[2] = clip16(c2 + c5); t[5] = clip16(c2 - c5);
    t[3] = clip16(c3 + b4); t[4] = clip16(c3 - b4);
}

static void dct(int32_t *t, unsigned n) {
    if (n == 2) { dct4(t); return; }
    if (n == 3) { dct8(t); return; }
    for (unsigned i = 0; i < (1u << n); ++i) {
        unsigned j = reverse(n, i);
        if (i < j) {
            int32_t temp = t[i];
            t[i] = t[j];
            t[j] = temp;
        }
    }
    unsigned i, j;
    if (n == 6) for (i = 0; i < 16; ++i) rotate(t, 32+i, 63-i, 63-4*reverse(4,i), 0);
    if (n >= 5) for (i = 0; i < 8; ++i) rotate(t, 16+i, 31-i, 6+8*reverse(3,7-i), 0);
    if (n == 6) for (i = 0; i < 16; ++i) butterfly(t, 32+2*i, 33+2*i, i&1);
    if (n >= 4) for (i = 0; i < 4; ++i) rotate(t, 8+i, 15-i, 12+16*reverse(2,3-i), 0);
    if (n >= 5) for (i = 0; i < 8; ++i) butterfly(t, 16+2*i, 17+2*i, i&1);
    if (n == 6) for (i = 0; i < 4; ++i) for (j = 0; j < 2; ++j)
        rotate(t, 62-4*i-j, 33+4*i+j, 60-16*reverse(2,i)+64*j, 1);
    if (n >= 3) for (i = 0; i < 2; ++i) rotate(t, 4+i, 7-i, 56-32*i, 0);
    if (n >= 4) for (i = 0; i < 4; ++i) butterfly(t, 8+2*i, 9+2*i, i&1);
    if (n >= 5) for (i = 0; i < 2; ++i) for (j = 0; j < 2; ++j)
        rotate(t, 30-4*i-j, 17+4*i+j, 24+64*j+32*(1-i), 1);
    if (n == 6) for (i = 0; i < 8; ++i) for (j = 0; j < 2; ++j)
        butterfly(t, 32+4*i+j, 35+4*i-j, i&1);
    for (i = 0; i < 2; ++i) rotate(t, 2*i, 2*i+1, 32+16*i, 1-i);
    if (n >= 3) for (i = 0; i < 2; ++i) butterfly(t, 4+2*i, 5+2*i, i);
    if (n >= 4) for (i = 0; i < 2; ++i) rotate(t, 14-i, 9+i, 48+64*i, 1);
    if (n >= 5) for (i = 0; i < 4; ++i) for (j = 0; j < 2; ++j)
        butterfly(t, 16+4*i+j, 19+4*i-j, i&1);
    if (n == 6) for (i = 0; i < 2; ++i) for (j = 0; j < 4; ++j)
        rotate(t, 61-8*i-j, 34+8*i+j, 56-32*i+64*(j>>1), 1);
    for (i = 0; i < 2; ++i) butterfly(t, i, 3-i, 0);
    if (n >= 3) rotate(t, 6, 5, 32, 1);
    if (n >= 4) for (i = 0; i < 2; ++i) for (j = 0; j < 2; ++j)
        butterfly(t, 8+4*i+j, 11+4*i-j, i);
    if (n >= 5) for (i = 0; i < 4; ++i) rotate(t, 29-i, 18+i, 48+64*(i>>1), 1);
    if (n == 6) for (i = 0; i < 4; ++i) for (j = 0; j < 4; ++j)
        butterfly(t, 32+8*i+j, 39+8*i-j, i&1);
    if (n >= 3) for (i = 0; i < 4; ++i) butterfly(t, i, 7-i, 0);
    if (n >= 4) for (i = 0; i < 2; ++i) rotate(t, 13-i, 10+i, 32, 1);
    if (n >= 5) for (i = 0; i < 2; ++i) for (j = 0; j < 4; ++j)
        butterfly(t, 16+8*i+j, 23+8*i-j, i);
    if (n == 6) for (i = 0; i < 8; ++i) rotate(t, 59-i, 36+i, i < 4 ? 48 : 112, 1);
    if (n >= 4) for (i = 0; i < 8; ++i) butterfly(t, i, 15-i, 0);
    if (n >= 5) for (i = 0; i < 4; ++i) rotate(t, 27-i, 20+i, 32, 1);
    if (n == 6) for (i = 0; i < 8; ++i) {
        butterfly(t, 32+i, 47-i, 0);
        butterfly(t, 48+i, 63-i, 1);
    }
    if (n >= 5) for (i = 0; i < 16; ++i) butterfly(t, i, 31-i, 0);
    if (n == 6) for (i = 0; i < 8; ++i) rotate(t, 55-i, 40+i, 32, 1);
    if (n == 6) for (i = 0; i < 32; ++i) butterfly(t, i, 63-i, 0);
}

static void adst(int32_t *t, unsigned n) {
    if (n == 2) {
        int32_t a = 1321 * t[0] + 3803 * t[2] + 2482 * t[3];
        int32_t b = 2482 * t[0] - 1321 * t[2] - 3803 * t[3];
        int32_t c = 3344 * t[1], d = 3344 * (t[0] - t[2] + t[3]);
        t[0] = bias_shift32(a + c, 12);
        t[1] = bias_shift32(b + c, 12);
        t[2] = bias_shift32(d, 12);
        t[3] = bias_shift32(a + b - c, 12);
        return;
    }
    unsigned size = 1u << n;
    int32_t permuted[16];
    for (unsigned i = 0; i < size; ++i)
        permuted[i] = t[(i & 1) ? i - 1 : size - 1 - i];
    for (unsigned i = 0; i < size / 2; ++i)
        rotate(permuted, 2*i, 2*i+1, 64 - (64 / size) * (1 + 4*i) / 2, 1);
    for (unsigned span = size; span >= 4; span /= 2) {
        for (unsigned base = 0; base < size; base += span)
            for (unsigned i = 0; i < span / 2; ++i)
                butterfly(permuted, base+i, base+span/2+i, 0);
        for (unsigned base = 0; base < size; base += span) {
            unsigned start = base + span / 2;
            unsigned stride = 128 / span;
            for (unsigned i = 0; i < span / 4; ++i) {
                unsigned a = start + i, b = start + span / 2 - 1 - i;
                int angle = 64 - (int)(stride * (2*i + 1));
                if (span == 8) {
                    a = start + 3*i;
                    b = start + 1 + i;
                } else if (span == 16) {
                    a = start + 2*(i/2) + (i&1 ? 5 : 0);
                    b = start + 2*(i/2) + (i&1 ? 4 : 1);
                    angle = (i&1 ? 8 + 32*(i/2) : 56 - 32*(i/2));
                }
                rotate(permuted, a, b, angle, 1);
            }
        }
    }
    for (unsigned i = 0; i < size; ++i) {
        unsigned j = reverse(n, i ^ (i >> 1));
        t[i] = i & 1 ? -permuted[j] : permuted[j];
    }
}

static void wht(int32_t *t, unsigned shift) {
    int32_t a = floor_shift(t[0], shift), c = floor_shift(t[1], shift);
    int32_t d = floor_shift(t[2], shift), b = floor_shift(t[3], shift);
    a += c;
    d -= b;
    int32_t e = floor_shift(a - d, 1);
    b = e - b;
    c = e - c;
    t[0] = a - b;
    t[1] = b;
    t[2] = c;
    t[3] = d + c;
}

enum Axis { DCT, ADST, FLIP, IDENTITY };

static const enum Axis itx_horizontal[16] = {
    DCT,DCT,ADST,ADST,DCT,FLIP,FLIP,FLIP,ADST,IDENTITY,IDENTITY,DCT,IDENTITY,ADST,IDENTITY,FLIP
};
static const enum Axis itx_vertical[16] = {
    DCT,ADST,DCT,ADST,FLIP,DCT,FLIP,ADST,FLIP,IDENTITY,DCT,IDENTITY,ADST,IDENTITY,FLIP,IDENTITY
};

static inline void axis(int32_t *t, unsigned n, enum Axis kind) {
    if (kind == DCT) dct(t, n);
    else if (kind == ADST || kind == FLIP) adst(t, n);
    else {
        static const int32_t scale[4] = {5793, 8192, 11586, 16384};
        int32_t sc = scale[n - 2];
        for (unsigned i = 0; i < (1u << n); ++i)
            t[i] = bias_shift32(t[i] * sc, 12);
    }
}

static int itx_validate(unsigned width, unsigned height, unsigned type, unsigned lossless,
                        unsigned *out_nw, unsigned *out_nh, unsigned *out_row_shift, unsigned *out_rect) {
    if (type >= 16 || width < 4 || height < 4 || width > 64 || height > 64 ||
        (width & (width - 1)) || (height & (height - 1)) ||
        width > height * 4 || height > width * 4 ||
        (lossless && (width != 4 || height != 4 || type != 0)) ||
        (width == 64 && itx_horizontal[type] != DCT) || (height == 64 && itx_vertical[type] != DCT) ||
        (width >= 32 && (itx_horizontal[type] == ADST || itx_horizontal[type] == FLIP)) ||
        (height >= 32 && (itx_vertical[type] == ADST || itx_vertical[type] == FLIP))) return 0;
    unsigned nw = av1_log2(width), nh = av1_log2(height);
    unsigned longer = nw > nh ? nw : nh, shorter = nw < nh ? nw : nh;
    unsigned row_shift = 0;
    if (!lossless) {
        if (longer == shorter) row_shift = longer < 4 ? longer - 2 : 2;
        else if (longer - shorter == 2 && longer >= 5) row_shift = 2;
        else row_shift = longer > 3;
    }
    *out_nw = nw; *out_nh = nh; *out_row_shift = row_shift; *out_rect = (longer - shorter == 1);
    return 1;
}

int av1_itx_sparse(unsigned width, unsigned height, unsigned type, unsigned lossless,
                   const uint32_t *sparse, unsigned nnz,
                   const uint8_t *prediction, int32_t *residual, uint8_t *pixels) {
    unsigned nw, nh, row_shift, rect;
    if (!itx_validate(width, height, type, lossless, &nw, &nh, &row_shift, &rect)) return 0;
    if (!nnz) {
        if (prediction && pixels && prediction != pixels)
            av1_copy(pixels, prediction, width * height);
        return 1;
    }
    enum Axis hkind = itx_horizontal[type], vkind = itx_vertical[type];

    /* Fast path: DC-only DCT_DCT (no row/col transforms needed). */
    if (nnz == 1 && (sparse[0] >> 16) == 0u && !lossless && hkind == DCT && vkind == DCT && prediction && pixels) {
        int32_t v = (int16_t)(sparse[0] & 0xffffu);
        if (rect) v = bias_shift32(v * 2896, 12);
        v = clip16(bias_shift32(v * 2896, 12));
        v = clip16(bias_shift32(v, row_shift));
        v = clip16(bias_shift32(v * 2896, 12));
        int32_t res = bias_shift32(v, 4);
        if (res) {
            unsigned area = width * height;
            for (unsigned i = 0; i < area; ++i) pixels[i] = clip8((int32_t)prediction[i] + res);
        } else if (prediction != pixels) {
            av1_copy(pixels, prediction, width * height);
        }
        return 1;
    }

    uint32_t row_mask = 0;
    unsigned max_r = 0;
    for (unsigned i = 0; i < nnz; ++i) {
        unsigned pos = sparse[i] >> 16;
        unsigned y = pos >> nw;
        if (y < 32u) {
            row_mask |= (1u << y);
            if (y > max_r) max_r = y;
        }
    }
    unsigned active_rows = max_r + 1u;
    av1_zero(residual, active_rows * width * sizeof(int32_t));
    for (unsigned i = 0; i < nnz; ++i) {
        unsigned pos = sparse[i] >> 16;
        unsigned y = pos >> nw, x = pos & (width - 1u);
        if (x < 32u && y < 32u) residual[pos] = (int16_t)(sparse[i] & 0xffffu);
    }

    int32_t line[64];
    for (unsigned y = 0; y < active_rows; ++y) {
        if (!((row_mask >> y) & 1u)) continue;
        int32_t *row = residual + y * width;
        if (rect) {
            for (unsigned x = 0; x < width; ++x)
                line[x] = x < 32u ? bias_shift32(row[x] * 2896, 12) : 0;
        } else {
            for (unsigned x = 0; x < width; ++x) line[x] = x < 32u ? row[x] : 0;
        }
        if (lossless) wht(line, 2);
        else axis(line, nw, hkind);
        for (unsigned x = 0; x < width; ++x) row[x] = clip16(bias_shift32(line[x], row_shift));
    }

    const unsigned flip_h = (hkind == FLIP);
    const unsigned flip_v = (vkind == FLIP);
    const unsigned col_shift = lossless ? 0u : 4u;
    if (prediction && pixels) {
        for (unsigned x = 0; x < width; ++x) {
            unsigned dst_x = flip_h ? (width - 1u - x) : x;
            int32_t any = 0;
            for (unsigned y = 0; y < active_rows; ++y) {
                int32_t v = ((row_mask >> y) & 1u) ? residual[y * width + x] : 0;
                line[y] = v;
                any |= v;
            }
            if (!any) {
                if (prediction != pixels) {
                    for (unsigned y = 0; y < height; ++y)
                        pixels[y * width + dst_x] = prediction[y * width + dst_x];
                }
                continue;
            }
            for (unsigned y = active_rows; y < height; ++y) line[y] = 0;
            if (lossless) wht(line, 0);
            else axis(line, nh, vkind);
            if (!flip_v) {
                for (unsigned y = 0; y < height; ++y) {
                    unsigned idx = y * width + dst_x;
                    pixels[idx] = clip8((int32_t)prediction[idx] + bias_shift32(line[y], col_shift));
                }
            } else {
                for (unsigned y = 0; y < height; ++y) {
                    unsigned idx = (height - 1u - y) * width + dst_x;
                    pixels[idx] = clip8((int32_t)prediction[idx] + bias_shift32(line[y], col_shift));
                }
            }
        }
        return 1;
    }

    for (unsigned x = 0; x < width; ++x) {
        for (unsigned y = 0; y < active_rows; ++y)
            line[y] = ((row_mask >> y) & 1u) ? residual[y * width + x] : 0;
        for (unsigned y = active_rows; y < height; ++y) line[y] = 0;
        if (lossless) wht(line, 0);
        else axis(line, nh, vkind);
        for (unsigned y = 0; y < height; ++y)
            residual[y * width + x] = bias_shift32(line[y], col_shift);
    }
    if (flip_h || flip_v) {
        for (unsigned y = 0; y < height; ++y) {
            unsigned yy = flip_v ? height - 1 - y : y;
            for (unsigned x = 0; x < width; ++x) {
                unsigned xx = flip_h ? width - 1 - x : x;
                unsigned a = y * width + x, b = yy * width + xx;
                if (a < b) {
                    int32_t temp = residual[a];
                    residual[a] = residual[b];
                    residual[b] = temp;
                }
            }
        }
    }
    return 1;
}

int av1_itx(unsigned width, unsigned height, unsigned type, unsigned lossless,
            const int32_t *coeff, const uint8_t *prediction, int32_t *residual, uint8_t *pixels) {
    uint32_t sparse[1024];
    unsigned nnz = 0;
    unsigned lim_w = width < 32u ? width : 32u;
    unsigned lim_h = height < 32u ? height : 32u;
    for (unsigned y = 0; y < lim_h; ++y) {
        for (unsigned x = 0; x < lim_w; ++x) {
            int32_t v = coeff[y * width + x];
            if (v) sparse[nnz++] = ((y * width + x) << 16) | (uint16_t)(int16_t)v;
        }
    }
    return av1_itx_sparse(width, height, type, lossless, sparse, nnz, prediction, residual, pixels);
}
