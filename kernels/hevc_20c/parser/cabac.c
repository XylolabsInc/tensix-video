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

static void renormalize(HevcCabac *c)
{
    do {
        c->range <<= 1;
        c->offset = (c->offset << 1) | hevc_flag(&c->bits);
    } while (c->range < 256);
}

unsigned hevc_cabac_decision(HevcCabac *c, unsigned ctx)
{
    unsigned model = c->model[ctx];
    unsigned state = model >> 1, mps = model & 1;
    uint32_t lps = range_lps[state][(c->range >> 6) & 3];
    uint32_t mps_range = c->range - lps;
    ++c->bins;
    if (c->offset < mps_range) {
        c->range = mps_range;
        c->model[ctx] = model + (state < 62 ? 2 : 0);
        if (mps_range < 256)
            renormalize(c);
        return mps;
    }
    c->offset -= mps_range;
    c->range = lps;
    c->model[ctx] = (next_lps[state] << 1) | (mps ^ (state == 0));
    renormalize(c);
    return mps ^ 1;
}

unsigned hevc_cabac_bypass(HevcCabac *c)
{
    ++c->bins;
    uint32_t offset = (c->offset << 1) | hevc_flag(&c->bits);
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
    if (c->range < 256)
        renormalize(c);
    return 0;
}

uint32_t hevc_bypass_bits(HevcCabac *c, unsigned n)
{
    uint32_t result = 0;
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
