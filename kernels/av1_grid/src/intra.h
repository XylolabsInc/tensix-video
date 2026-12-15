// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_INTRA_H
#define AV1_INTRA_H

#include "intra_records.h"
#include "tile.h"

enum {
    AV1_RECON_LUMA_MAX = AV1_MI_CAPACITY * 4,
    AV1_RECON_PICTURE_BYTES = AV1_RECON_LUMA_MAX * AV1_RECON_LUMA_MAX * 3 / 2,
    AV1_RECON_SB_BORDER = 34
};

typedef struct {
    const uint8_t *plane[3];
    unsigned width, height, stride;
    unsigned valid;
} Av1RefPic;

typedef struct {
    unsigned modes[AV1_CFL + 1], angles, filtered_edges, upsampled_edges, recursive, palette;
    unsigned blocks, transforms;
} Av1IntraCounts;

typedef struct {
    unsigned inter_blocks, compound_blocks, obmc_blocks, local_warp_blocks, global_warp_blocks;
    unsigned wedge_blocks, diffwtd_blocks, distwtd_blocks, interintra_blocks, scaled_blocks;
} Av1InterCounts;

typedef struct {
    Av1ReconTile tile;
    Av1ReconBlock block;
    Av1IntraCounts counts;
    Av1InterCounts inter_counts;
    const Av1RefPic *refs;
    uint8_t *frame[3];
    unsigned stride, height;
    unsigned sb_row, sb_col, max_luma_x, max_luma_y;
    unsigned palette_width[2], palette_height[2];
    unsigned block_is_inter;
    uint8_t modes[2][AV1_MI_CELLS];
    uint8_t decoded[3][AV1_RECON_SB_BORDER][AV1_RECON_SB_BORDER];
    union {
        uint8_t palette_map[2][64 * 64];
        int16_t inter_buf[64 * 64];
    };
    uint8_t prediction[64 * 64];
    uint8_t inter_mask[64 * 64];
    int32_t residual[64 * 64];
} Av1IntraState;

void av1_intra_tile(Av1IntraState *s, const Av1ReconTile *tile, uint8_t *picture);
void av1_intra_block(Av1IntraState *s, const Av1ReconBlock *block);
void av1_intra_begin_inter(Av1IntraState *s, unsigned row, unsigned col, unsigned bw, unsigned bh);
void av1_intra_mark_decoded(Av1IntraState *s, unsigned plane, unsigned x, unsigned y, unsigned w, unsigned h);
void av1_intra_predict_ii(Av1IntraState *s, unsigned plane, unsigned x, unsigned y,
                          unsigned w, unsigned h, unsigned ii_mode,
                          unsigned above_avail, unsigned left_avail, uint8_t *dst);
void av1_intra_palette(Av1IntraState *s, const Av1ReconPalette *map, const uint8_t *tokens);
int av1_intra_reconstruct(Av1IntraState *s, const Av1ReconTx *tx, const uint32_t *sparse);

#endif
