// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_TILE_INTERNAL_H
#define AV1_TILE_INTERNAL_H

#include "bits.h"
#include "itx.h"
#include "tile.h"

enum { PART_NONE, PART_HORZ, PART_VERT, PART_SPLIT, PART_HORZ_A, PART_HORZ_B,
       PART_VERT_A, PART_VERT_B, PART_HORZ_4, PART_VERT_4 };
enum { REF_INTRA, REF_LAST, REF_LAST2, REF_LAST3, REF_GOLD, REF_BWD, REF_ALT2, REF_ALT, REF_NONE = 255 };
enum { MODE_NEAREST = 13, MODE_NEAR, MODE_GLOBAL, MODE_NEW, MODE_NN, MODE_NEARNEAR,
       MODE_NNEW, MODE_NEWN, MODE_NEARNEW, MODE_NEWNEAR, MODE_GLOBALGLOBAL, MODE_NEWNEW };

typedef struct {
    Av1TileState *state;
    Av1Cdfs *cdf;
    const Av1Parser *parser;
    const Av1Frame *f;
    const Av1Tables *t;
    Av1FrameResult *result;
    Av1Entropy e;
    unsigned row0, col0, row1, col1, sb, sb_row, sb_col;
    int q, lf[4], wiener[3][2][3], sgr[3][2];
    uint8_t deltas, cdef[2][2];
} Tile;

typedef struct {
    unsigned row, col, size, bw, bh, chroma;
    unsigned tx, lossless, intrabc, palette[2];
    uint8_t color[2][8];
    uint8_t palette_v[8];
    int8_t angle[2], alpha[2];
    int filter_intra;
    Av1Mi mode;
    const Av1Mi *above, *left;
} Block;

static inline unsigned cell_index(const Tile *s, unsigned row, unsigned col) {
    return row * s->f->mi_cols + col;
}

static inline Av1Mi *cell(Tile *s, unsigned row, unsigned col) {
    return &grid_cell(cell_index(s, row, col), true).mode;
}

static inline unsigned symbol(Tile *s, uint16_t *cdf, unsigned n) {
    return av1_symbol(&s->e, cdf, n);
}

static inline unsigned literal(Tile *s, unsigned n) {
    return av1_literal(&s->e, n);
}

static inline unsigned literal_uniform(Tile *s, unsigned count) {
    if (count <= 1) return 0;
    unsigned n = av1_log2(count);
    unsigned unused = (2u << n) - count;
    unsigned value = literal(s, n);
    return value < unused ? value : (value << 1) - unused + literal(s, 1);
}

static inline unsigned bwidth(const Tile *s, unsigned size) { return 1u << s->t->Mi_Width_Log2[size]; }
static inline unsigned bheight(const Tile *s, unsigned size) { return 1u << s->t->Mi_Height_Log2[size]; }
static inline unsigned txwidth(const Tile *s, unsigned tx) { return s->t->Tx_Width[tx] / 4; }
static inline unsigned txheight(const Tile *s, unsigned tx) { return s->t->Tx_Height[tx] / 4; }

static inline unsigned intra_frame(const Tile *s) {
    return s->f->type == AV1_KEY || s->f->type == AV1_INTRA_ONLY;
}

static inline unsigned feature(const Tile *s, const Block *b, unsigned which) {
    return s->f->segments.enabled[b->mode.segment][which];
}

static inline unsigned plane_block(const Tile *s, unsigned size, unsigned plane) {
    return s->t->Subsampled_Size[size][plane != 0][plane != 0];
}

static inline int block_q(const Tile *s, const Block *b, int base) {
    return av1_clip(base + s->f->segments.value[b->mode.segment][0], 0, 255);
}

static inline void fail(Tile *s, enum Av1Status error) {
    if (s->e.bits.status == AV1_OK) s->e.bits.status = error;
}

static inline int valid_reference(const Tile *s, unsigned slot) {
    return s->parser->ref[slot].valid && s->state->reference_valid[slot];
}

void av1_read_modes(Tile *s, Block *b);
void av1_read_inter(Tile *s, Block *b);
void av1_project_motion(Tile *s);
void av1_save_motion(Tile *s, unsigned slot);
void av1_build_inter_record(Tile *s, const Block *b, Av1ReconInter *rec);
void av1_read_palette(Tile *s, Block *b);
void av1_read_palette_tokens(Tile *s, const Block *b);
void av1_read_coeffs(Tile *s, const Block *b, unsigned plane, unsigned x, unsigned y, unsigned tx);

static inline void emit_intra_tx(Tile *s, const Block *b, unsigned plane, unsigned x, unsigned y,
                                 unsigned tx, unsigned type, const uint32_t *sparse, unsigned nnz) {
    if (s->state->reconstruct && (!b->mode.inter || nnz > 0)) {
        Av1ReconTx record = {plane, x * 4, y * 4, s->t->Tx_Width[tx], s->t->Tx_Height[tx],
                             type, b->lossless, nnz};
        fail(s, s->state->reconstruct(s->state->recon_context, AV1_RECON_TX, &record, nnz ? sparse : NULL));
    }
}

#endif
