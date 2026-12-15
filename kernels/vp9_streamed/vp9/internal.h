// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef VP9_PARSE_INTERNAL_H
#define VP9_PARSE_INTERNAL_H

#include <stddef.h>
#include "vp9.h"

enum { VP9_INTRA, VP9_LAST, VP9_GOLDEN, VP9_ALTREF };
enum { VP9_REGULAR, VP9_SMOOTH, VP9_SHARP, VP9_BILINEAR, VP9_SWITCHABLE };
enum { VP9_SINGLE, VP9_COMPOUND, VP9_REFERENCE_SELECT };
enum { VP9_TX_SELECT = 4 };

extern const Vp9Probs vp9_defaults;
extern const uint8_t vp9_intra_partition[16][3];
extern const uint8_t vp9_intra_y[10][10][9];
extern const uint8_t vp9_intra_uv[10][9];
extern const uint8_t vp9_inv_map[255], vp9_pareto[128][8];
extern const uint16_t *const vp9_scans[4][3];

static inline unsigned vp9_min(unsigned a, unsigned b)
{
    return a < b ? a : b;
}

static inline unsigned vp9_ones(uint32_t bits)
{
    unsigned count = 0;
    while (bits) {
        bits &= bits - 1;
        ++count;
    }
    return count;
}

static inline void vp9_zero(void *dst, size_t len)
{
    uint8_t *p = dst;
    while (len--)
        *p++ = 0;
}

static inline void vp9_copy(void *dst, const void *src, size_t len)
{
    uint8_t *d = dst;
    const uint8_t *p = src;
    while (len--)
        *d++ = *p++;
}

#endif
