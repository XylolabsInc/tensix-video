// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Tables from the VP9 specification v0.7 and libvpx vp9/common/vp9_entropymode.c and vp9_entropymv.c.
// The libvpx notice is in NOTICE.

/* VP9 Profile 0 normative inter probability tables (VP9 v0.7 section 10). */
#ifndef VP9ENC_V2_TABLES_H
#define VP9ENC_V2_TABLES_H

#include <stdint.h>

enum {
    VP9_V2_NEARESTMV = 10,
    VP9_V2_NEARMV = 11,
    VP9_V2_ZEROMV = 12,
    VP9_V2_NEWMV = 13,
};

enum {
    VP9_V2_REF_INTRA = 0,
    VP9_V2_REF_LAST = 1,
};

static const uint8_t vp9enc_v2_partition_probs[16][3] = {
    { 199, 122, 141 }, { 147, 63, 159 }, { 148, 133, 118 }, { 121, 104, 114 },
    { 174, 73, 87 }, { 92, 41, 83 }, { 82, 99, 50 }, { 53, 39, 39 },
    { 177, 58, 59 }, { 68, 26, 63 }, { 52, 79, 25 }, { 17, 14, 12 },
    { 222, 34, 30 }, { 72, 16, 44 }, { 58, 32, 12 }, { 10, 7, 6 },
};

static const uint8_t vp9enc_v2_y_mode_probs[4][9] = {
    { 65, 32, 18, 144, 162, 194, 41, 51, 98 },
    { 132, 68, 18, 165, 217, 196, 45, 40, 78 },
    { 173, 80, 19, 176, 240, 193, 64, 35, 46 },
    { 221, 135, 38, 194, 248, 121, 96, 85, 29 },
};

static const uint8_t vp9enc_v2_uv_mode_probs[3][9] = {
    { 120, 7, 76, 176, 208, 126, 28, 54, 103 },
    { 48, 12, 154, 155, 139, 90, 34, 117, 119 },
    { 67, 6, 25, 204, 243, 158, 13, 21, 96 },
};

static const uint8_t vp9enc_v2_inter_mode_probs[7][3] = {
    { 2, 173, 34 }, { 7, 145, 85 }, { 7, 166, 63 }, { 7, 94, 66 },
    { 8, 64, 46 }, { 17, 81, 31 }, { 25, 29, 30 },
};

static const uint8_t vp9enc_v2_is_inter_probs[4] = { 9, 102, 187, 225 };

static const uint8_t vp9enc_v2_single_ref_probs[5][2] = {
    { 33, 16 }, { 77, 74 }, { 142, 142 }, { 172, 170 }, { 238, 247 },
};

static const uint8_t vp9enc_v2_mv_joint_probs[3] = { 32, 64, 96 };
static const uint8_t vp9enc_v2_mv_sign_probs[2] = { 128, 128 };
static const uint8_t vp9enc_v2_mv_class_probs[2][10] = {
    { 224, 144, 192, 168, 192, 176, 192, 198, 198, 245 },
    { 216, 128, 176, 160, 176, 176, 192, 198, 198, 208 },
};
static const uint8_t vp9enc_v2_mv_class0_probs[2] = { 216, 208 };
static const uint8_t vp9enc_v2_mv_bits_probs[2][10] = {
    { 136, 140, 148, 160, 176, 192, 224, 234, 234, 240 },
    { 136, 140, 148, 160, 176, 192, 224, 234, 234, 240 },
};
static const uint8_t vp9enc_v2_mv_class0_fr_probs[2][2][3] = {
    { { 128, 128, 64 }, { 96, 112, 64 } },
    { { 128, 128, 64 }, { 96, 112, 64 } },
};
static const uint8_t vp9enc_v2_mv_fr_probs[2][3] = {
    { 64, 96, 64 }, { 64, 96, 64 },
};

static const int8_t vp9enc_v2_mv_off_16x16[8][2] = {
    { -1, 0 }, { 0, -1 }, { -1, 1 }, { 1, -1 },
    { -1, -1 }, { -3, 0 }, { 0, -3 }, { -3, -3 }
};

static const int8_t vp9enc_v2_mv_off_8x8[8][2] = {
    { -1, 0 }, { 0, -1 }, { -1, -1 }, { -2, 0 },
    { 0, -2 }, { -2, -1 }, { -1, -2 }, { -2, -2 }
};

#endif /* VP9ENC_V2_TABLES_H */
