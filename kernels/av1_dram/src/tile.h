// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_TILE_H
#define AV1_TILE_H

#include "av1.h"
#include "intra_records.h"
#include "tables.h"

enum { AV1_MI_CAPACITY = 480, AV1_MI_ROWS = 272, AV1_MI_CELLS = AV1_MI_CAPACITY * AV1_MI_ROWS };
typedef struct {
    Av1ModeCdf mode;
    Av1CoeffCdf coeff;
    uint16_t delta_lf[4][5];
    uint16_t mv_joint[2][5], mv_class[2][2][12], mv_sign[2][2][3];
    uint16_t mv_bit[2][2][10][3], mv_class0_bit[2][2][3];
    uint16_t mv_class0_fr[2][2][2][5], mv_fr[2][2][5];
    uint16_t mv_class0_hp[2][2][3], mv_hp[2][2][3];
} Av1Cdfs;

/*
 * inter_pack: bits 0..1 motion_mode (0..2), bits 2..4 compound_type (0..4),
 *             bits 5..6 interintra_mode (0..3), bit 7 wedge_sign_or_mask
 * inter_extra: bits 0..3 wedge_index (0..15), bit 4 interintra,
 *              bit 5 wedge_interintra, bit 6 compound_idx, bit 7 compound_group
 */
typedef struct {
    uint8_t block_size, tx_size, tx_type, mode, uv, inter, skip, skip_mode, segment, seg_pred;
    uint8_t ref[2], filter[2], inter_pack, inter_extra;
    int16_t mv[2][2];
} Av1Mi;

static inline unsigned av1_mi_motion_mode(const Av1Mi *m) { return m->inter_pack & 3u; }
static inline unsigned av1_mi_compound_type(const Av1Mi *m) { return (m->inter_pack >> 2) & 7u; }
static inline unsigned av1_mi_interintra_mode(const Av1Mi *m) { return (m->inter_pack >> 5) & 3u; }
static inline unsigned av1_mi_wedge_sign_or_mask(const Av1Mi *m) { return (m->inter_pack >> 7) & 1u; }
static inline unsigned av1_mi_wedge_index(const Av1Mi *m) { return m->inter_extra & 15u; }
static inline unsigned av1_mi_interintra(const Av1Mi *m) { return (m->inter_extra >> 4) & 1u; }
static inline unsigned av1_mi_wedge_interintra(const Av1Mi *m) { return (m->inter_extra >> 5) & 1u; }
static inline unsigned av1_mi_compound_idx(const Av1Mi *m) { return (m->inter_extra >> 6) & 1u; }
static inline unsigned av1_mi_compound_group(const Av1Mi *m) { return (m->inter_extra >> 7) & 1u; }

typedef struct {
    int16_t mv[2];
    uint8_t reference;
} Av1Motion;

struct ModeCell {
    Av1Mi mode;
    uint8_t size[2], color[2][8];
};
inline ModeCell& grid_cell(unsigned i, bool writing) {
    return store::item<ModeCell,64>(store::grid, i, writing);
}
inline Av1Motion& history_motion(unsigned slot, unsigned i, bool writing) {
    return store::item<Av1Motion,8>(store::motion, slot * (store::arg(store::max_cells) / 4) + i, writing);
}
inline Av1Motion& projected_motion(unsigned i, bool writing) {
    return store::item<Av1Motion,8>(store::projected, i, writing);
}
inline Pixels segment_map(unsigned slot) {
    return {store::arg(store::segments) + slot * store::arg(store::max_cells)};
}

struct Av1FilterFrame;

typedef struct {
    const Av1Tables *tables;
    const Av1ModeCdf *mode_defaults;
    const Av1CoeffDefaults *coeff_defaults;
#ifdef AV1_COLLECT_FILTERS
    struct Av1FilterFrame *filters;
#endif
    void (*observe_mode)(void *arg, unsigned row, unsigned col, const Av1Mi *mode);
    void (*observe_tx)(void *arg, unsigned plane, unsigned col, unsigned row,
                       unsigned width, unsigned height,
                       unsigned type, unsigned lossless, const int32_t *dequant);
    void *observer;
    Av1ReconSink reconstruct;
    void *recon_context;
    Av1Cdfs cdf_pool[11];
    uint8_t ref_cdf_idx[8];
    uint8_t initial_idx, active_idx, saved_idx, pad_idx;
    uint8_t reference_valid[8];
    uint16_t ref_rows[8], ref_cols[8];
    uint8_t ref_hints[8][8];
    uint8_t history_slot[8];
    uint8_t above_level[3][AV1_MI_CAPACITY], left_level[3][AV1_MI_CAPACITY];
    int8_t above_dc[3][AV1_MI_CAPACITY], left_dc[3][AV1_MI_CAPACITY];
    uint8_t palette_tokens[64 * 64];
    int32_t quant[1024], dequant[4096];
    uint32_t sparse_tx[1024];
} Av1TileState;

enum Av1Status av1_decode_tile(void *context, const Av1Parser *parser, unsigned tile,
                             Input data, size_t length, Av1FrameResult *result);
enum Av1Status av1_finish_tiles(void *context, const Av1Parser *parser);

#endif
