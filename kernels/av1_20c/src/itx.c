#include "itx.h"

/* Section 7.13. Coefficients entering each Main 8-bit transform are 16-bit. */
static const uint16_t cos_quarter[65] = {
    4096,4095,4091,4085,4076,4065,4052,4036,4017,3996,3973,3948,3920,3889,3857,3822,
    3784,3745,3703,3659,3612,3564,3513,3461,3406,3349,3290,3229,3166,3102,3035,2967,
    2896,2824,2751,2675,2598,2520,2440,2359,2276,2191,2106,2019,1931,1842,1751,1660,
    1567,1474,1380,1285,1189,1092,995,897,799,700,601,501,401,301,201,101,0
};

static int32_t bias_shift(int64_t value, unsigned shift) {
    if (!shift) return (int32_t)value;
    const int64_t biased = value + (INT64_C(1) << (shift - 1));
    return (int32_t)(biased >> shift);
}

static int32_t floor_shift(int32_t value, unsigned shift) {
    return value >> shift;
}

static int32_t clip16(int32_t value) {
    return value < -32768 ? -32768 : value > 32767 ? 32767 : value;
}

static unsigned reverse(unsigned n, unsigned value) {
    unsigned reversed = 0;
    for (unsigned i = 0; i < n; ++i) {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    return reversed;
}

static int32_t cos128(int angle) {
    unsigned index = (unsigned)angle & 255;
    int sign = 1;
    if (index > 128) index = 256 - index;
    if (index > 64) {
        index = 128 - index;
        sign = -1;
    }
    return sign * cos_quarter[index];
}

static void rotate(int32_t *t, unsigned a, unsigned b, int angle, unsigned swap) {
    int32_t u = t[a], v = t[b], c = cos128(angle), s = cos128(angle - 64);
    int32_t x = bias_shift((int64_t)u * c - (int64_t)v * s, 12);
    int32_t y = bias_shift((int64_t)u * s + (int64_t)v * c, 12);
    t[a] = swap ? y : x;
    t[b] = swap ? x : y;
}

static void butterfly(int32_t *t, unsigned a, unsigned b, unsigned swap) {
    int32_t x = t[a], y = t[b];
    t[swap ? b : a] = clip16(x + y);
    t[swap ? a : b] = clip16(swap ? y - x : x - y);
}

static void dct(int32_t *t, unsigned n) {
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
        int64_t a = 1321LL*t[0] + 3803LL*t[2] + 2482LL*t[3];
        int64_t b = 2482LL*t[0] - 1321LL*t[2] - 3803LL*t[3];
        int64_t c = 3344LL*t[1], d = 3344LL*(t[0] - t[2] + t[3]);
        t[0] = bias_shift(a + c, 12);
        t[1] = bias_shift(b + c, 12);
        t[2] = bias_shift(d, 12);
        t[3] = bias_shift(a + b - c, 12);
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

static void axis(int32_t *t, unsigned n, enum Axis kind) {
    if (kind == DCT) dct(t, n);
    else if (kind == ADST || kind == FLIP) adst(t, n);
    else {
        const int32_t scale[4] = {5793, 8192, 11586, 16384};
        for (unsigned i = 0; i < (1u << n); ++i)
            t[i] = bias_shift((int64_t)t[i] * scale[n - 2], 12);
    }
}

int av1_itx(unsigned width, unsigned height, unsigned type, unsigned lossless,
            const int32_t *coeff, const uint8_t *prediction, int32_t *residual, uint8_t *pixels) {
    static const enum Axis horizontal[16] = {
        DCT,DCT,ADST,ADST,DCT,FLIP,FLIP,FLIP,ADST,IDENTITY,IDENTITY,DCT,IDENTITY,ADST,IDENTITY,FLIP
    };
    static const enum Axis vertical[16] = {
        DCT,ADST,DCT,ADST,FLIP,DCT,FLIP,ADST,FLIP,IDENTITY,DCT,IDENTITY,ADST,IDENTITY,FLIP,IDENTITY
    };
    if (type >= 16 || width < 4 || height < 4 || width > 64 || height > 64 ||
        (width & (width - 1)) || (height & (height - 1)) ||
        width > height * 4 || height > width * 4 ||
        (lossless && (width != 4 || height != 4 || type != 0)) ||
        (width == 64 && horizontal[type] != DCT) || (height == 64 && vertical[type] != DCT) ||
        (width >= 32 && (horizontal[type] == ADST || horizontal[type] == FLIP)) ||
        (height >= 32 && (vertical[type] == ADST || vertical[type] == FLIP))) return 0;
    unsigned nw = 2, nh = 2;
    while ((1u << nw) != width) ++nw;
    while ((1u << nh) != height) ++nh;
    unsigned longer = nw > nh ? nw : nh, shorter = nw < nh ? nw : nh;
    unsigned row_shift = 0;
    if (!lossless) {
        if (longer == shorter) row_shift = longer < 4 ? longer - 2 : 2;
        else if (longer - shorter == 2 && longer >= 5) row_shift = 2;
        else row_shift = longer > 3;
    }
    int32_t line[64];
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            int32_t value = x < 32 && y < 32 ? coeff[y * width + x] : 0;
            line[x] = longer - shorter == 1 ? bias_shift((int64_t)value * 2896, 12) : value;
        }
        if (lossless) wht(line, 2);
        else axis(line, nw, horizontal[type]);
        for (unsigned x = 0; x < width; ++x)
            residual[y * width + x] = clip16(bias_shift(line[x], row_shift));
    }
    for (unsigned x = 0; x < width; ++x) {
        for (unsigned y = 0; y < height; ++y) line[y] = residual[y * width + x];
        if (lossless) wht(line, 0);
        else axis(line, nh, vertical[type]);
        for (unsigned y = 0; y < height; ++y)
            residual[y * width + x] = bias_shift(line[y], lossless ? 0 : 4);
    }
    for (unsigned y = 0; y < height; ++y) {
        unsigned yy = vertical[type] == FLIP ? height - 1 - y : y;
        for (unsigned x = 0; x < width; ++x) {
            unsigned xx = horizontal[type] == FLIP ? width - 1 - x : x;
            unsigned a = y * width + x, b = yy * width + xx;
            if (a < b) {
                int32_t temp = residual[a];
                residual[a] = residual[b];
                residual[b] = temp;
            }
            if (prediction && pixels) {
                int32_t value = prediction[a] + residual[a];
                pixels[a] = (uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value);
            }
        }
    }
    return 1;
}
