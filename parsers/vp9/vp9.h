// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef XYLO_VP9_H
#define XYLO_VP9_H

#include <stdint.h>

#ifndef VP9_MAX_WIDTH
#define VP9_MAX_WIDTH 8192
#endif
#ifndef VP9_MAX_HEIGHT
#define VP9_MAX_HEIGHT 4608
#endif
#define VP9_COLS ((VP9_MAX_WIDTH + 63) / 64 * 8)
#define VP9_ROWS ((VP9_MAX_HEIGHT + 63) / 64 * 8)

enum {
    VP9_OK, VP9_INVALID, VP9_UNSUPPORTED, VP9_LIMIT, VP9_REFERENCE, VP9_STOPPED
};

typedef int (*Vp9Emit)(void *opaque, char type,
                       const int32_t *fields, uint32_t count);

typedef struct {
    int16_t y, x;
} Vp9Vector;

typedef struct {
    Vp9Vector mv[2][4];
    uint8_t mode[4], size, segment, skip, tx, uv, filter;
    int8_t ref[2];
} Vp9Mi;

typedef struct {
    uint8_t coef[4][2][2][6][6][3];
    uint8_t part[16][3], y[4][9], uv[10][9], skip[3], inter[4];
    uint8_t compound[5], comp_ref[5], single[5][2], tx[4][2][3];
    uint8_t inter_mode[7][3], filter[4][2], joint[3];
    uint8_t sign[2], mv_class[2][10], class0[2], bits[2][10];
    uint8_t class0_fr[2][2][3], fr[2][3], class0_hp[2], hp[2];
} Vp9Probs;

typedef struct {
    uint32_t width, height, render_width, render_height;
} Vp9Size;

/* Allocate in static storage or in caller-managed memory. */
typedef struct {
    Vp9Mi grid[2][VP9_ROWS][VP9_COLS];
    uint8_t segment_map[VP9_ROWS][VP9_COLS];
    Vp9Probs probs, context[4];
    uint32_t counts[sizeof(Vp9Probs)][2];
    Vp9Size reference[8], previous, size;
    int32_t feature[8][4];
    uint8_t feature_on[8][4], seg_probs[7], seg_pred[3], seg_absolute;
    uint8_t part_above[VP9_COLS], part_left[VP9_ROWS];
    uint8_t seg_above[VP9_COLS], seg_left[VP9_ROWS];
    uint8_t nz_above[3][2 * VP9_COLS], nz_left[3][2 * VP9_ROWS];
    int8_t lf_ref[4], lf_mode[2], delta_q[3];
    uint8_t lf_level, lf_sharpness, lf_delta_enabled, color_space, color_range;
    uint32_t frame, current, previous_show, previous_key;
    int status;
} Vp9State;

void vp9_init(Vp9State *state);
int vp9_parse(Vp9State *state, const uint8_t *buf, uint32_t len,
              Vp9Emit emit, void *opaque);

#endif
