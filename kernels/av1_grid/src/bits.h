// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_BITS_H
#define AV1_BITS_H

#include "av1.h"

static inline unsigned av1_min(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned av1_max(unsigned a, unsigned b) { return a > b ? a : b; }
static inline int av1_clip(int value, int lo, int hi) {
    return value < lo ? lo : value > hi ? hi : value;
}

static inline void av1_zero(void *dest, size_t size) {
    uint8_t *b = (uint8_t *)dest;
    while (size && ((uintptr_t)b & 3u)) {
        *b++ = 0;
        --size;
    }
    uint32_t *w = (uint32_t *)b;
    size_t words = size >> 2;
    while (words >= 4) {
        w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 0;
        w += 4;
        words -= 4;
    }
    while (words--) *w++ = 0;
    b = (uint8_t *)w;
    size &= 3u;
    while (size--) *b++ = 0;
}

static inline void av1_copy(void *dest, const void *src, size_t size) {
    uint8_t *d = (uint8_t *)dest;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u) {
        uint32_t *dw = (uint32_t *)d;
        const uint32_t *sw = (const uint32_t *)s;
        size_t words = size >> 2;
        while (words >= 4) {
            dw[0] = sw[0]; dw[1] = sw[1]; dw[2] = sw[2]; dw[3] = sw[3];
            dw += 4; sw += 4; words -= 4;
        }
        while (words--) *dw++ = *sw++;
        d = (uint8_t *)dw;
        s = (const uint8_t *)sw;
        size &= 3u;
    }
    while (size--) *d++ = *s++;
}

static inline unsigned av1_log2(unsigned value) {
    return value > 1u ? 31u - (unsigned)__builtin_clz(value) : 0u;
}

static inline uint32_t av1_bits(Av1Bits *b, unsigned width) {
    uint32_t value = 0;
    if (width > 32) {
        b->status = AV1_INVALID;
        return 0;
    }
    while (width && b->byte < b->size) {
        unsigned take = av1_min(width, 8 - b->bit);
        unsigned shift = 8 - b->bit - take;
        value = (value << take) | ((b->data[b->byte] >> shift) & ((1u << take) - 1));
        b->bit += take;
        width -= take;
        if (b->bit == 8) {
            b->bit = 0;
            ++b->byte;
        }
    }
    if (width) b->status = AV1_TRUNCATED;
    return value;
}

static inline int av1_signed(Av1Bits *b, unsigned width) {
    unsigned sign = 1u << (width - 1);
    unsigned value = av1_bits(b, width);
    return (int)(value & (sign - 1)) - (int)(value & sign);
}

static inline unsigned av1_ns(Av1Bits *b, unsigned n) {
    if (n <= 1) return 0;
    unsigned width = av1_log2(n) + 1;
    unsigned spare = (1u << width) - n;
    unsigned value = av1_bits(b, width - 1);
    return value < spare ? value : (value << 1) - spare + av1_bits(b, 1);
}

static inline uint32_t av1_leb(Av1Bits *b) {
    uint32_t value = 0;
    for (unsigned i = 0; i < 8; ++i) {
        unsigned byte = av1_bits(b, 8);
        unsigned payload = byte & 127;
        if ((i == 4 && payload > 15) || (i > 4 && payload)) {
            b->status = AV1_INVALID;
            return 0;
        }
        if (i < 5) value |= payload << (7 * i);
        if (!(byte & 128)) return value;
    }
    b->status = AV1_INVALID;
    return 0;
}

void av1_read_sequence(Av1Bits *bits, Av1Sequence *sequence);
void av1_read_frame_header(Av1Bits *bits, Av1Parser *parser, unsigned temporal, unsigned spatial);

#endif
