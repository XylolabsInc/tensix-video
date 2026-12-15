// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "bits.h"

static inline uint32_t entropy_take_bits(Av1Entropy *r, unsigned width) {
    if (!width) return 0;
    int32_t cnt = r->bitcnt;
    uint32_t buf = r->bitbuf;
    if (cnt < (int32_t)width) {
        size_t byte = r->bits.byte;
        size_t size = r->bits.size;
        const uint8_t *d = r->bits.data;
        if (byte + 2 <= size) {
            buf = (buf << 16) | ((uint32_t)d[byte] << 8) | (uint32_t)d[byte + 1];
            byte += 2;
            cnt += 16;
        } else if (byte < size) {
            buf = (buf << 8) | (uint32_t)d[byte++];
            cnt += 8;
        }
        while (cnt < (int32_t)width && byte < size) {
            buf = (buf << 8) | (uint32_t)d[byte++];
            cnt += 8;
        }
        r->bits.byte = byte;
        if (cnt < (int32_t)width) {
            r->bits.status = AV1_TRUNCATED;
            r->bitbuf = buf;
            r->bitcnt = cnt;
            return 0;
        }
    }
    cnt -= (int32_t)width;
    r->bitbuf = buf;
    r->bitcnt = cnt;
    return (buf >> cnt) & ((1u << width) - 1u);
}

/* AV1 specification section 8.2. The window holds complemented input bits. */
void av1_entropy_init(Av1Entropy *r, const uint8_t *data, size_t size, unsigned adapt) {
    av1_zero(r, sizeof(*r));
    r->bits.data = data;
    r->bits.size = size;
    r->adapt = adapt;
    if (!size || size > INT32_MAX / 8) {
        r->bits.status = size ? AV1_CAPACITY : AV1_TRUNCATED;
        return;
    }
    unsigned take = size == 1 ? 8 : 15;
    r->remaining = (int32_t)(size * 8) - 15;
    r->value = 32767u ^ (entropy_take_bits(r, take) << (15 - take));
    r->range = 32768;
}

static inline void entropy_renorm(Av1Entropy *r, uint32_t diff, uint32_t low) {
    unsigned bits = (unsigned)__builtin_clz(diff) - 16u;
    int32_t rem = r->remaining;
    uint32_t input = 0;
    if (bits) {
        unsigned take = rem > 0 ? (bits < (unsigned)rem ? bits : (unsigned)rem) : 0u;
        if (take) input = entropy_take_bits(r, take) << (bits - take);
    }
    r->range = diff << bits;
    r->value = input ^ (((r->value - low + 1u) << bits) - 1u);
    rem -= (int32_t)bits;
    r->remaining = rem;
    ++r->symbols;
    if (rem < -14) r->bits.status = AV1_INVALID;
}

__attribute__((noinline)) unsigned av1_symbol(Av1Entropy *r, uint16_t *cdf, unsigned n) {
    if (r->bits.status != AV1_OK) return 0;
    if (n == 2) {
        if (cdf[1] != 32768u || cdf[2] > 32u) {
            r->bits.status = AV1_INVALID;
            return 0;
        }
        uint32_t rng = r->range, val = r->value;
        uint32_t low = (((rng >> 8) * ((32768u - cdf[0]) >> 6)) >> 1) + 4u;
        unsigned sym;
        uint32_t diff, base;
        if (val >= low) {
            if (val >= rng || rng <= low) {
                r->bits.status = AV1_INVALID;
                return 0;
            }
            sym = 0;
            diff = rng - low;
            base = low;
        } else {
            if (!low) {
                r->bits.status = AV1_INVALID;
                return 0;
            }
            sym = 1;
            diff = low;
            base = 0;
        }
        entropy_renorm(r, diff, base);
        if (r->adapt && r->bits.status == AV1_OK) {
            unsigned cnt = cdf[2];
            unsigned rate = 4u + (cnt > 15u) + (cnt > 31u);
            unsigned p = cdf[0];
            cdf[0] = (uint16_t)(sym ? (p - (p >> rate)) : (p + ((32768u - p) >> rate)));
            if (cnt < 32u) cdf[2] = (uint16_t)(cnt + 1u);
        }
        return sym;
    }
    if (n < 2 || n > 16 || cdf[n - 1] != 32768u || cdf[n] > 32u) {
        r->bits.status = AV1_INVALID;
        return 0;
    }
    uint32_t rng = r->range, val = r->value;
    uint32_t r8 = rng >> 8;
    uint32_t high = rng, low = 0, bias = 4u * (n - 1u);
    unsigned k, last = n - 1u;
    for (k = 0; k < last; ++k, bias -= 4u) {
        low = ((r8 * ((32768u - cdf[k]) >> 6)) >> 1) + bias;
        if (val >= low) break;
        high = low;
    }
    if (k == last) low = 0;
    if (high <= low || val >= high) {
        r->bits.status = AV1_INVALID;
        return 0;
    }
    entropy_renorm(r, high - low, low);
    if (r->adapt && r->bits.status == AV1_OK) {
        unsigned cnt = cdf[n];
        unsigned lg = 31u - (unsigned)__builtin_clz(n);
        unsigned rate = 3u + (cnt > 15u) + (cnt > 31u) + (lg < 2u ? lg : 2u);
        unsigned i = 0;
        for (; i < k; ++i) {
            unsigned p = cdf[i];
            cdf[i] = (uint16_t)(p - (p >> rate));
        }
        for (; i < last; ++i) {
            unsigned p = cdf[i];
            cdf[i] = (uint16_t)(p + ((32768u - p) >> rate));
        }
        if (cnt < 32u) cdf[n] = (uint16_t)(cnt + 1u);
    }
    return k;
}

__attribute__((noinline)) uint32_t av1_literal(Av1Entropy *r, unsigned width) {
    uint32_t value = 0;
    if (width > 32) {
        r->bits.status = AV1_INVALID;
        return 0;
    }
    if (!width || r->bits.status != AV1_OK) return 0;
    uint32_t rng = r->range, val = r->value;
    int32_t rem = r->remaining;
    for (unsigned i = 0; i < width; ++i) {
        uint32_t low = ((rng & ~255u) >> 1) + 4u;
        unsigned bit;
        uint32_t diff, base;
        if (val >= low) {
            if (val >= rng || rng <= low) {
                r->bits.status = AV1_INVALID;
                return 0;
            }
            bit = 0;
            diff = rng - low;
            base = low;
        } else {
            bit = 1;
            diff = low;
            base = 0;
        }
        unsigned bits = (unsigned)__builtin_clz(diff) - 16u;
        uint32_t input = 0;
        if (bits) {
            unsigned take = rem > 0 ? (bits < (unsigned)rem ? bits : (unsigned)rem) : 0u;
            if (take) input = entropy_take_bits(r, take) << (bits - take);
        }
        rng = diff << bits;
        val = input ^ (((val - base + 1u) << bits) - 1u);
        rem -= (int32_t)bits;
        ++r->symbols;
        if (rem < -14) {
            r->bits.status = AV1_INVALID;
            r->range = rng;
            r->value = val;
            r->remaining = rem;
            return 0;
        }
        value = (value << 1) | bit;
    }
    r->range = rng;
    r->value = val;
    r->remaining = rem;
    return value;
}

enum Av1Status av1_entropy_finish(const Av1Entropy *r) {
    if (r->bits.status != AV1_OK) return r->bits.status;
    size_t consumed = r->bits.byte * 8u - (size_t)r->bitcnt;
    unsigned rewind = av1_min(15, (unsigned)(r->remaining + 15));
    if (consumed < rewind) return AV1_INVALID;
    size_t position = consumed - rewind;
    uint8_t mask = (uint8_t)(128u >> (position & 7));
    size_t byte = position / 8;
    if (byte >= r->bits.size || (r->bits.data[byte++] & ((mask << 1) - 1)) != mask)
        return AV1_INVALID;
    for (; byte < r->bits.size; ++byte)
        if (r->bits.data[byte]) return AV1_INVALID;
    return AV1_OK;
}
