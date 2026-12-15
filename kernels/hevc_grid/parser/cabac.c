// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"
#include "cabac_tables.inc"

typedef char HevcContextCount[H_MODELS == HEVC_CONTEXTS ? 1 : -1];

/* H.265 Table 9-53. States 0..61 advance on an MPS, and 62 saturates. */
static const uint8_t next_lps[64] = {
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63
};

static inline uint32_t cabac_fast_bits(HevcBits *b, unsigned n)
{
    uint32_t pos = b->pos;
    uint32_t byte_idx = b->base + (pos >> 3);
    HevcSource *s = b->src;
    if (!b->error && (pos >> 3) + 2 < b->size &&
        byte_idx >= s->win_start && byte_idx + 2 < s->win_end) {
        const uint8_t *p = s->buf + (byte_idx - s->win_start);
        uint32_t word = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2];
        b->pos = pos + n;
        return (word >> (24 - (pos & 7) - n)) & ((1u << n) - 1);
    }
    return hevc_bits(b, n);
}

static inline unsigned cabac_fast_bit(HevcBits *b)
{
    uint32_t pos = b->pos;
    uint32_t byte_idx = b->base + (pos >> 3);
    HevcSource *s = b->src;
    if (!b->error && (pos >> 3) < b->size &&
        byte_idx >= s->win_start && byte_idx < s->win_end) {
        b->pos = pos + 1;
        return (s->buf[byte_idx - s->win_start] >> (7 - (pos & 7))) & 1;
    }
    return hevc_flag(b);
}

void hevc_cabac_models(HevcCabac *c, unsigned type, unsigned qp)
{
    for (unsigned i = 0; i < HEVC_CONTEXTS; ++i) {
        unsigned v = init_value[type][i];
        int slope = 5 * (int)(v >> 4) - 45;
        int offset = 8 * (int)(v & 15) - 16;
        int pre = hevc_clip(((slope * (int)qp) >> 4) + offset, 1, 126);
        c->model[i] = pre >= 64 ? ((pre - 64) << 1) | 1 : (63 - pre) << 1;
    }
}

void hevc_cabac_restart(HevcCabac *c)
{
    c->range = 510;
    c->offset = hevc_bits(&c->bits, 9);
    if (c->offset >= 510)
        c->bits.error = HEVC_INVALID;
}

static const uint8_t renorm_shift[256] = {
    8,8,7,7,6,6,6,6,5,5,5,5,5,5,5,5,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};

static inline void renormalize_multi(HevcCabac *c)
{
    unsigned range = c->range;
    unsigned shift = renorm_shift[range];
    c->range = range << shift;
    c->offset = (c->offset << shift) | cabac_fast_bits(&c->bits, shift);
}

__attribute__((optimize("O2")))
unsigned hevc_cabac_decision(HevcCabac *c, unsigned ctx)
{
    unsigned model = c->model[ctx];
    unsigned state = model >> 1, mps = model & 1;
    uint32_t range = c->range;
    uint32_t lps = range_lps[state][(range >> 6) & 3];
    uint32_t mps_range = range - lps;
    ++c->bins;
    if (c->offset < mps_range) {
        c->model[ctx] = model + (state < 62 ? 2 : 0);
        if (mps_range < 256) {
            c->range = mps_range << 1;
            c->offset = (c->offset << 1) | cabac_fast_bit(&c->bits);
        } else {
            c->range = mps_range;
        }
        return mps;
    }
    c->offset -= mps_range;
    c->range = lps;
    c->model[ctx] = (next_lps[state] << 1) | (mps ^ (state == 0));
    renormalize_multi(c);
    return mps ^ 1;
}

__attribute__((optimize("O2")))
unsigned hevc_cabac_bypass(HevcCabac *c)
{
    ++c->bins;
    uint32_t offset = (c->offset << 1) | cabac_fast_bit(&c->bits);
    unsigned value = offset >= c->range;
    c->offset = value ? offset - c->range : offset;
    return value;
}

unsigned hevc_cabac_terminate(HevcCabac *c)
{
    ++c->bins;
    c->range -= 2;
    if (c->offset >= c->range)
        return 1;
    if (c->range < 256) {
        c->range <<= 1;
        c->offset = (c->offset << 1) | cabac_fast_bit(&c->bits);
    }
    return 0;
}

__attribute__((optimize("O2")))
uint32_t hevc_bypass_bits(HevcCabac *c, unsigned n)
{
    uint32_t result = 0;
    if (n == 0)
        return 0;
    if (n <= 16) {
        c->bins += n;
        uint32_t bits = cabac_fast_bits(&c->bits, n);
        uint32_t range = c->range;
        uint32_t offset = c->offset;
        for (unsigned i = n; i--;) {
            offset = (offset << 1) | ((bits >> i) & 1);
            unsigned val = offset >= range;
            offset -= val ? range : 0;
            result = (result << 1) | val;
        }
        c->offset = offset;
        return result;
    }
    for (unsigned i = 0; i < n; ++i)
        result = (result << 1) | hevc_cabac_bypass(c);
    return result;
}

unsigned hevc_unary(HevcCabac *c, unsigned max)
{
    unsigned n = 0;
    while (n < max && hevc_cabac_bypass(c))
        ++n;
    return n;
}

uint32_t hevc_eg(HevcCabac *c, unsigned k, unsigned max_prefix)
{
    unsigned n = 0;
    while (hevc_cabac_bypass(c)) {
        if (++n > max_prefix || c->bits.error) {
            c->bits.error = HEVC_INVALID;
            return 0;
        }
    }
    return (1u << (k + n)) - (1u << k) + hevc_bypass_bits(c, k + n);
}
