// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_INTRA_RECORDS_H
#define AV1_INTRA_RECORDS_H

#include "av1.h"

enum Av1ReconEvent {
    AV1_RECON_TILE = 1,
    AV1_RECON_BLOCK,
    AV1_RECON_PALETTE,
    AV1_RECON_TX,
    AV1_RECON_END,
    AV1_RECON_INTER,
    AV1_RECON_SB
};

enum Av1IntraMode {
    AV1_DC, AV1_PRED_V, AV1_PRED_H, AV1_D45, AV1_D135, AV1_D113, AV1_D157,
    AV1_D203, AV1_D67, AV1_SMOOTH, AV1_SMOOTH_V, AV1_SMOOTH_H,
    AV1_PAETH, AV1_CFL
};

enum Av1MotionMode {
    AV1_MOTION_SIMPLE = 0,
    AV1_MOTION_OBMC = 1,
    AV1_MOTION_LOCALWARP = 2
};

enum Av1CompType {
    AV1_COMP_WEDGE = 0,
    AV1_COMP_DIFFWTD = 1,
    AV1_COMP_AVERAGE = 2,
    AV1_COMP_INTRA = 3,
    AV1_COMP_DISTANCE = 4
};

/* Tile and block coordinates use 4x4 luma units. Transform coordinates use samples. */
typedef struct {
    unsigned width, height, mi_cols, mi_rows;
    unsigned row_start, row_end, col_start, col_end, sb_size, intra_edge, monochrome;
} Av1ReconTile;

typedef struct {
    uint16_t tile_idx, sb_row, sb_col, pad;
} Av1ReconSb;

typedef struct {
    unsigned row, col, width, height;
    uint8_t mode[2], palette_size[2], colors[3][8];
    int8_t angle[2], alpha[2], filter;
} Av1ReconBlock;

typedef struct {
    unsigned chroma, width, height;
} Av1ReconPalette;

typedef struct {
    unsigned plane, x, y, width, height, type, lossless, nnz;
} Av1ReconTx;

typedef struct {
    int16_t mv[2];
    uint8_t ref_slot;
    uint8_t filter[2];
    uint16_t x4, y4;
    uint8_t step4;
} Av1ObmcCand;

typedef struct {
    int16_t mv[2][2];
    uint8_t ref_slot[2];
    uint8_t filter[2];
    uint8_t is_compound;
} Av1SubInter;

typedef struct {
    uint16_t row, col;
    uint8_t size, bw, bh, chroma;
    uint8_t is_compound, motion_mode, compound_type, intrabc;
    uint8_t interintra, interintra_mode, wedge_interintra;
    uint8_t wedge_index, wedge_sign_or_mask;
    uint8_t fwd_weight, bck_weight;
    uint8_t ref_slot[2];
    uint8_t filter[2];
    uint8_t use_warp[2];
    uint8_t above_avail, left_avail;
    uint8_t above_chroma_avail, left_chroma_avail;
    uint8_t sub_chroma;
    uint8_t obmc_above_n, obmc_left_n;
    int16_t mv[2][2];
    int32_t warp_params[2][6];
    Av1SubInter sub_mv[4];
    Av1ObmcCand obmc_above[4];
    Av1ObmcCand obmc_left[4];
} Av1ReconInter;

typedef enum Av1Status (*Av1ReconSink)(void *context, enum Av1ReconEvent event,
                                     const void *header, const void *payload);

#endif
