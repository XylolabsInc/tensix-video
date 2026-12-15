// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

/* Table 9-50, with the final 4x4 scan position inferred when significant. */
static const uint8_t sig4[16] = {
    0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8
};

/* Precomputed up-right diagonal scan orders for 2x2, 4x4, and 8x8 grids. */
static const uint8_t diag2[4] = {0, 2, 1, 3};
static const uint8_t diag4[16] = {
    0, 4, 1, 8, 5, 2, 12, 9, 6, 3, 13, 10, 7, 14, 11, 15
};
static const uint8_t diag8[64] = {
    0, 8, 1, 16, 9, 2, 24, 17, 10, 3, 32, 25, 18, 11, 4, 40,
    33, 26, 19, 12, 5, 48, 41, 34, 27, 20, 13, 6, 56, 49, 42, 35,
    28, 21, 14, 7, 57, 50, 43, 36, 29, 22, 15, 58, 51, 44, 37, 30,
    23, 59, 52, 45, 38, 31, 60, 53, 46, 39, 61, 54, 47, 62, 55, 63
};

static inline unsigned scan_pos_fast(unsigned side, unsigned scan, unsigned i)
{
    if (scan == 0) {
        if (side == 1) return 0;
        if (side == 2) return diag2[i];
        if (side == 4) return diag4[i];
        if (side == 8) return diag8[i];
        return hevc_diagonal(side, i);
    }
    if (scan == 2) {
        unsigned mask = side - 1;
        unsigned sh = side == 1 ? 0 : side == 2 ? 1 : side == 4 ? 2 : 3;
        return ((i & mask) << sh) + (i >> sh);
    }
    return i;
}

static unsigned last_prefix(HevcCabac *c, unsigned base, unsigned log2, unsigned chroma)
{
    unsigned offset = chroma ? 15 : 3 * (log2 - 2) + ((log2 - 1) >> 2);
    unsigned shift = chroma ? log2 - 2 : (log2 + 1) >> 2;
    unsigned stop = 2 * log2 - 1;
    unsigned prefix = 0;
    while (prefix < stop && hevc_cabac_decision(c, base + offset + (prefix >> shift)))
        ++prefix;
    return prefix;
}

static unsigned last_position(HevcCabac *c, unsigned prefix)
{
    if (prefix <= 3)
        return prefix;
    unsigned n = (prefix >> 1) - 1;
    return ((2 + (prefix & 1)) << n) + hevc_bypass_bits(c, n);
}

static unsigned sig_context(unsigned log2, unsigned scan, unsigned chroma,
                            unsigned x, unsigned y, unsigned neighbors)
{
    unsigned ctx = 0;
    if (log2 == 2) {
        ctx = sig4[4 * y + x];
    } else if (x || y) {
        unsigned px = x & 3, py = y & 3;
        switch (neighbors) {
        case 0: ctx = px + py == 0 ? 2 : px + py < 3; break;
        case 1: ctx = py < 2 ? 2 - py : 0; break;
        case 2: ctx = px < 2 ? 2 - px : 0; break;
        default: ctx = 2; break;
        }
        if (chroma) {
            ctx += log2 == 3 ? 9 : 12;
        } else {
            ctx += (x | y) >= 4 ? 3 : 0;
            ctx += log2 == 3 ? (scan == 0 ? 9 : 15) : 21;
        }
    }
    return H_SIG + (chroma ? 27 : 0) + ctx;
}

static uint32_t level_remainder(HevcCabac *c, unsigned rice)
{
    unsigned prefix = hevc_unary(c, 4);
    if (prefix == 4)
        return (4u << rice) + hevc_eg(c, rice + 1, 15 - rice);
    return (prefix << rice) + hevc_bypass_bits(c, rice);
}

static inline unsigned coefficient_pos(unsigned log2, unsigned g_log2, unsigned g,
                                       unsigned n)
{
    unsigned g_mask = (1u << g_log2) - 1;
    unsigned x = ((g & g_mask) << 2) + (n & 3);
    unsigned y = ((g >> g_log2) << 2) + (n >> 2);
    return (y << log2) + x;
}

static void group_levels(HevcJob *j, unsigned set, unsigned chroma, unsigned hide,
                         const uint8_t *positions, unsigned count, const uint16_t *raster,
                         unsigned *last_ctx)
{
    HevcCabac *c = &j->cabac;
    uint8_t base[16], signs[16];
    unsigned c1 = 1, first_greater = 16;
    for (unsigned i = 0; i < count; ++i) {
        unsigned greater = i < 8 && hevc_cabac_decision(c, H_GREATER1 + 4 * set +
                                                       (chroma ? 16 : 0) + c1);
        base[i] = 1 + greater;
        if (greater && first_greater == 16)
            first_greater = i;
        if (i < 8)
            c1 = greater ? 0 : (c1 > 0 && c1 < 3 ? c1 + 1 : c1);
    }
    *last_ctx = c1;
    if (first_greater != 16)
        base[first_greater] += hevc_cabac_decision(c, H_GREATER2 + set + (chroma ? 4 : 0));
    for (unsigned i = 0; i < count; ++i)
        signs[i] = !(hide && i == count - 1) && hevc_cabac_bypass(c);
    unsigned rice = 0, parity = 0;
    for (unsigned i = 0; i < count; ++i) {
        unsigned threshold = i >= 8 ? 1 : i == first_greater ? 3 : 2;
        uint32_t abs_level = base[i];
        if (abs_level == threshold) {
            abs_level += level_remainder(c, rice);
            if (abs_level > (3u << rice) && rice < 4)
                ++rice;
        }
        parity ^= abs_level & 1;
        unsigned sign = hide && i == count - 1 ? parity : signs[i];
        if (abs_level > 32767 + sign) {
            c->bits.error = HEVC_INVALID;
            return;
        }
        j->levels[raster[positions[i]]] = sign ? -(int32_t)abs_level : (int32_t)abs_level;
    }
}

__attribute__((optimize("O2")))
void hevc_residual(HevcJob *j, const HevcCu *cu, HevcTb *tb, unsigned intra_mode)
{
    HevcCabac *c = &j->cabac;
    unsigned log2 = tb->log2_size, side = 1u << log2;
    unsigned chroma = tb->component != 0;
    unsigned g_log2 = log2 - 2, group_side = 1u << g_log2;
    unsigned g_mask = group_side - 1, s_mask = side - 1;
    unsigned scan = 0;
    if (cu->pred == HEVC_INTRA && (log2 == 2 || (log2 == 3 && !chroma))) {
        if (intra_mode >= 6 && intra_mode <= 14)
            scan = 2;
        else if (intra_mode >= 22 && intra_mode <= 30)
            scan = 1;
    }
    if (j->slice->pps->transform_skip && !cu->bypass && log2 == 2)
        tb->transform_skip = hevc_cabac_decision(c, H_TS + chroma);
    unsigned px = last_prefix(c, H_LAST_X, log2, chroma);
    unsigned py = last_prefix(c, H_LAST_Y, log2, chroma);
    unsigned x = last_position(c, px);
    unsigned y = last_position(c, py);
    if (scan == 2) {
        unsigned tmp = x;
        x = y;
        y = tmp;
    }
    if (x >= side || y >= side || c->bits.error) {
        c->bits.error = HEVC_INVALID;
        return;
    }
    uint8_t groups[64], inner[16], coded[64];
    unsigned g_count = group_side * group_side;
    hevc_clear(coded, g_count);
    hevc_clear(j->levels, side * side * sizeof(j->levels[0]));
    for (unsigned i = 0; i < g_count; ++i)
        groups[i] = scan_pos_fast(group_side, scan, i);
    for (unsigned i = 0; i < 16; ++i)
        inner[i] = scan_pos_fast(4, scan, i);
    unsigned last_group = 0, last = 0;
    unsigned xy_group = ((y >> 2) << g_log2) + (x >> 2);
    unsigned xy_inner = ((y & 3) << 2) + (x & 3);
    while (groups[last_group] != xy_group)
        ++last_group;
    while (inner[last] != xy_inner)
        ++last;

    unsigned previous = 1;
    for (int g = (int)last_group; g >= 0 && !c->bits.error; --g) {
        unsigned group = groups[g], gx = group & g_mask, gy = group >> g_log2;
        unsigned nearby = (gx + 1 < group_side ? coded[group + 1] : 0) |
                          (gy + 1 < group_side ? coded[group + group_side] << 1 : 0);
        unsigned infer_dc = g != 0 && (unsigned)g != last_group;
        coded[group] = !infer_dc || hevc_cabac_decision(c, H_CODED_GROUP + 2 * chroma + (nearby != 0));
        if (!coded[group])
            continue;
        uint16_t raster[16];
        for (unsigned i = 0; i < 16; ++i)
            raster[i] = coefficient_pos(log2, g_log2, group, inner[i]);
        uint8_t positions[16];
        unsigned count = 0;
        int n = 15;
        if ((unsigned)g == last_group) {
            positions[count++] = last;
            n = (int)last - 1;
        }
        for (; n >= 0; --n) {
            unsigned p = raster[n];
            if ((n == 0 && infer_dc && count == 0) ||
                hevc_cabac_decision(c, sig_context(log2, scan, chroma, p & s_mask, p >> log2, nearby)))
                positions[count++] = n;
        }
        if (count) {
            unsigned set = (g != 0 && !chroma ? 2 : 0) + (previous == 0);
            unsigned hide = j->slice->pps->sign_hide && !cu->bypass &&
                            positions[0] - positions[count - 1] > 3;
            group_levels(j, set, chroma, hide, positions, count, raster, &previous);
        }
    }
}
