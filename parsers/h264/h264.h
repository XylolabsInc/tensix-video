// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef XYLO_H264_H
#define XYLO_H264_H

#include <stdint.h>

#ifndef H264_MAX_MBS
#define H264_MAX_MBS 36864
#endif

#define H264_DPB 17
#define H264_REF_LIST 32
#ifdef TENSIX_VIDEO_RECONSTRUCT
#define H264_MAX_MMCO 255
#else
#define H264_MAX_MMCO 32
#endif

enum {
    H264_OK, H264_INVALID, H264_UNSUPPORTED, H264_LIMIT, H264_REFERENCE, H264_STOPPED
};

typedef int (*H264Emit)(void *opaque, char type,
                        const int32_t *fields, uint32_t count);

typedef struct {
    uint8_t values[64], present, use_default;
} H264Scaling;

typedef struct {
    H264Scaling scaling[8];
    int32_t cycle_delta[255], nonref_delta, bottom_delta, expected_delta;
    uint32_t width, height, display_width, display_height;
    uint16_t crop[4];
    uint8_t constraints, matrix_present, restriction, reorder, buffering;
    uint8_t valid, profile, level, log_frame_num, poc_type, log_poc;
    uint8_t delta_zero, cycle, max_refs, gaps, direct8, transform_bypass;
} H264Sps;

typedef struct {
    H264Scaling scaling[8];
    uint8_t valid, sps, cabac, bottom_poc, l0, l1, weighted, bipred;
    uint8_t matrix_present, deblock, constrained, redundant, tx8;
    int8_t init_qp, chroma_qp[2];
} H264Pps;

typedef struct {
    int16_t x, y;
} H264Vector;

typedef struct {
    uint32_t identity; /* 0 for intra, otherwise picture ID and reference-zero bit. */
    H264Vector mv;
} H264Colocated;

typedef struct {
#ifndef TENSIX_VIDEO_RECONSTRUCT
    H264Colocated block[H264_MAX_MBS][16];
#endif
    int32_t number, poc, long_index;
    uint32_t id, width, height;
    uint8_t used, missing;
} H264Reference;

typedef struct {
    H264Vector mv[2];
    int8_t ref[2], mode;
    uint8_t dx[2], dy[2], direct, order;
} H264Cell;

typedef struct {
    H264Cell cell[16];
    uint8_t nz[3][16], dc[3];
    int8_t type, skipped, cbp, tx8, chroma, intra, pcm;
} H264Mb;

typedef struct {
    uint32_t op, a, b;
} H264Mmco;

typedef struct {
    H264Mmco mark[H264_MAX_MMCO];
    int32_t number, frame_offset, poc, top, bottom, poc_msb, poc_lsb;
    int32_t delta_bottom, delta[2];
    uint32_t discard_prior, priority, pps, idr_id, idr, ref, adaptive, long_term, mmco5;
} H264Picture;

/* Allocate in static storage or in caller-managed memory. */
typedef struct {
    H264Sps sps[32];
    H264Pps pps[256];
    H264Reference dpb[H264_DPB];
#ifndef TENSIX_VIDEO_RECONSTRUCT
    H264Mb mb[H264_MAX_MBS];
#endif
    H264Picture pic;
    int32_t prev_ref_num, prev_num, prev_offset, prev_ref_msb, prev_ref_lsb, max_long;
    uint32_t frame, next_mb, slot, active, have_picture;
    int status;
} H264State;

void h264_init(H264State *state);
int h264_parse(H264State *state, const uint8_t *buf, uint32_t len,
               H264Emit emit, void *opaque);
int h264_finish(H264State *state);

#endif
