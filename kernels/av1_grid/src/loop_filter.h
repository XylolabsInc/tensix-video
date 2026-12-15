// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_LOOP_FILTER_H
#define AV1_LOOP_FILTER_H

#include "tile.h"

enum {
    AV1_FILTER_SIDE = AV1_MI_CAPACITY * 4,
    AV1_FILTER_64 = AV1_FILTER_SIDE / 64,
    AV1_FILTER_PICTURE_BYTES = AV1_FILTER_SIDE * AV1_FILTER_SIDE * 3 / 2,
    AV1_FILTER_SKIP = 1,
    AV1_FILTER_MOTION_MODE = 2
};

typedef struct {
    /* Width and height are log2 counts of 4 samples, in the low/high three bits. */
    uint8_t tx[2], block[2], segment_ref, flags;
} Av1FilterCell;

typedef struct {
    uint8_t cdef;
    int8_t delta[4];
} Av1FilterSb64;

typedef struct {
    uint8_t type, sgr_set;
    int8_t wiener[2][3], sgr[2];
} Av1FilterUnit;

typedef struct Av1FilterFrame {
    Av1Frame frame;
    uint32_t monochrome, cdef, identity_matrix;
    Av1FilterSb64 sb64[AV1_FILTER_64][AV1_FILTER_64];
    Av1FilterUnit lr[3][AV1_FILTER_64][AV1_FILTER_64];
    Av1FilterCell mi[AV1_MI_CELLS];
} Av1FilterFrame;

typedef struct {
    uint32_t deblock_samples[4]; /* 4-, 6-, 8-, and 14-sample filters */
    uint32_t cdef_blocks, cdef_skips;
    uint32_t wiener_units, sgr_units, none_units, boundaries;
} Av1LoopCounts;

typedef struct {
    unsigned stride, rows;
} Av1PictureLayout;

enum { AV1_GRAIN_LUMA_W = 82, AV1_GRAIN_LUMA_H = 73, AV1_GRAIN_UV_W = 44, AV1_GRAIN_UV_H = 38 };
typedef struct {
    int8_t luma[AV1_GRAIN_LUMA_H * AV1_GRAIN_LUMA_W];
    int8_t chroma[2][AV1_GRAIN_UV_H * AV1_GRAIN_UV_W];
    uint8_t offset[AV1_FILTER_SIDE / 32][AV1_FILTER_SIDE / 32];
    uint8_t scaling[3][256];
} Av1GrainScratch;

void av1_deblock_pass_slice(const Av1FilterFrame *metadata, uint8_t *pixels, Av1PictureLayout layout,
                            unsigned pass, uint32_t rank, uint32_t n_workers, Av1LoopCounts *counts);
void av1_deblock(const Av1FilterFrame *metadata, uint8_t *pixels, Av1PictureLayout layout,
                 Av1LoopCounts *counts);
void av1_cdef_slice(const Av1FilterFrame *metadata, const uint8_t *pixels, uint8_t *result,
                    Av1PictureLayout layout, uint32_t rank, uint32_t n_workers, Av1LoopCounts *counts);
void av1_cdef(const Av1FilterFrame *metadata, const uint8_t *pixels, uint8_t *result,
              Av1PictureLayout layout, Av1LoopCounts *counts);
void av1_restore_slice(const Av1FilterFrame *metadata, const uint8_t *deblocked,
                       const uint8_t *cdef, uint8_t *result, Av1PictureLayout layout,
                       uint32_t rank, uint32_t n_workers, Av1LoopCounts *counts);
void av1_restore(const Av1FilterFrame *metadata, const uint8_t *deblocked,
                 const uint8_t *cdef, uint8_t *result, Av1PictureLayout layout,
                 Av1LoopCounts *counts);
void av1_synthesize_grain(const Av1FilterFrame *metadata, const uint8_t *reference, uint8_t *display,
                          Av1PictureLayout layout, Av1GrainScratch *scratch);

#endif
