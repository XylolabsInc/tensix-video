// SPDX-License-Identifier: LGPL-2.1-or-later
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Tables derived from FFmpeg libavcodec/vp9dsp.c and libvpx vp9/common/vp9_filter.c.
// See COPYING.LGPLv2.1 and NOTICE.

/* VP9 Profile 0 normative subpel filter and high-precision MV tables (VP9 v0.7). */
#ifndef VP9ENC_V5_TABLES_H
#define VP9ENC_V5_TABLES_H

#include <stdint.h>

/* High-precision MV eighth-pel probabilities (VP9 v0.7 §10.4). */
static const uint8_t vp9enc_v5_mv_class0_hp_probs[2] = { 160, 160 };
static const uint8_t vp9enc_v5_mv_hp_probs[2] = { 128, 128 };

/* Regular 8-tap separable interpolation filter, 16 phases (VP9 v0.7 §8.5.2.4).
 * Phase 0 is identity; phases 9..15 mirror phases 7..1.
 */
static const int16_t vp9enc_v5_subpel_taps[16][8] = {
    {  0,  0,   0, 128,   0,   0,  0,  0 },
    {  0,  1,  -5, 126,   8,  -3,  1,  0 },
    { -1,  3, -10, 122,  18,  -6,  2,  0 },
    { -1,  4, -13, 118,  27,  -9,  3, -1 },
    { -1,  4, -16, 112,  37, -11,  4, -1 },
    { -1,  5, -18, 105,  48, -14,  4, -1 },
    { -1,  5, -19,  97,  58, -16,  5, -1 },
    { -1,  6, -19,  88,  68, -18,  5, -1 },
    { -1,  6, -19,  78,  78, -19,  6, -1 },
    { -1,  5, -18,  68,  88, -19,  6, -1 },
    { -1,  5, -16,  58,  97, -19,  5, -1 },
    { -1,  4, -14,  48, 105, -18,  5, -1 },
    { -1,  4, -11,  37, 112, -16,  4, -1 },
    { -1,  3,  -9,  27, 118, -13,  4, -1 },
    {  0,  2,  -6,  18, 122, -10,  3, -1 },
    {  0,  1,  -3,   8, 126,  -5,  1,  0 },
};

#endif /* VP9ENC_V5_TABLES_H */
