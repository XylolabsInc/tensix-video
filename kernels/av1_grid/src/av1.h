// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_H
#define AV1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum Av1Status {
    AV1_OK, AV1_TRUNCATED, AV1_INVALID, AV1_UNSUPPORTED, AV1_CAPACITY, AV1_TIMEOUT
};

enum Av1FrameType { AV1_KEY, AV1_INTER, AV1_INTRA_ONLY, AV1_SWITCH };
enum Av1Restoration { AV1_RESTORE_NONE, AV1_RESTORE_WIENER,
                      AV1_RESTORE_SGRPROJ, AV1_RESTORE_SWITCHABLE };

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t byte;
    unsigned bit;
    enum Av1Status status;
} Av1Bits;

typedef struct {
    Av1Bits bits;
    int32_t remaining;
    uint32_t range, value, symbols;
    uint32_t bitbuf;
    int32_t bitcnt;
    unsigned adapt;
} Av1Entropy;

void av1_entropy_init(Av1Entropy *reader, const uint8_t *data, size_t size, unsigned adapt);
unsigned av1_symbol(Av1Entropy *reader, uint16_t *cdf, unsigned alphabet);
uint32_t av1_literal(Av1Entropy *reader, unsigned width);
enum Av1Status av1_entropy_finish(const Av1Entropy *reader);

typedef struct {
    uint8_t apply, scaling_from_luma, scaling, lag, ar_shift, scale_shift;
    uint8_t overlap, restricted, points[3], point[3][16][2];
    int16_t ar[3][25];
    uint8_t mult[2], luma_mult[2];
    uint16_t seed, offset[2];
} Av1Grain;

typedef struct {
    uint8_t enabled[8][8];
    int16_t value[8][8];
} Av1Segments;

typedef struct {
    uint8_t level[4], sharpness, delta_enabled;
    int8_t ref_delta[8], mode_delta[2];
} Av1LoopFilter;

typedef struct {
    uint32_t max_width, max_height;
    uint16_t op_idc[32];
    uint8_t op_count, model[32], equal_interval, removal_bits, presentation_bits;
    uint8_t still, reduced, width_bits, height_bits, delta_id_bits, frame_id_bits;
    uint8_t sb128, filter_intra, intra_edge, interintra, masked, warped, dual_filter;
    uint8_t hint_bits, joint, ref_mvs, screen, integer_mv, superres, cdef, restoration;
    uint8_t monochrome, separate_uv_q, grain, identity_matrix;
} Av1Sequence;

typedef struct {
    uint32_t width, height, upscaled_width, render_width, render_height;
    uint16_t mi_cols, mi_rows;
    uint8_t type, show, showable, existing, existing_index, resilient, refresh, superres_denom;
    uint8_t order_hint, primary, refs[7], skip_refs[2];
    uint16_t id;
    uint8_t disable_cdf, disable_end_cdf, screen, integer_mv, intrabc, high_precision;
    uint8_t filter, motion_switchable, ref_mvs, ref_select, skip_mode, warped, reduced_tx;
    uint8_t tile_cols, tile_rows, log_cols, log_rows, tile_size_bytes;
    uint16_t col_start[65], row_start[65], context_tile;
    uint8_t q, qm[3], using_qmatrix, delta_q, delta_q_res;
    int8_t dc[3], ac[3];
    uint8_t segmented, update_map, temporal_map, seg_preskip, last_seg;
    uint8_t lossless[8], coded_lossless, all_lossless, tx_mode;
    uint8_t delta_lf, delta_lf_res, delta_lf_multi;
    uint8_t cdef_bits, damping, cdef_pri[2][8], cdef_sec[2][8];
    uint8_t lr_type[3];
    uint16_t lr_size[3];
    uint8_t gm_type[7];
    int32_t gm[7][6];
    Av1Segments segments;
    Av1LoopFilter lf;
    Av1Grain grain;
} Av1Frame;

typedef struct {
    uint32_t upscaled_width, height, render_width, render_height;
    uint16_t id;
    uint8_t valid, order_hint, type, showable;
    int32_t gm[7][6];
    Av1Segments segments;
    Av1LoopFilter lf;
    Av1Grain grain;
} Av1Ref;

typedef struct {
    uint32_t number, width, height, type, show, existing, tiles;
    uint32_t symbols, blocks, transforms, coefficient_checksum;
} Av1FrameResult;

typedef struct {
    uint32_t obus, temporal_units, frames, tiles;
    uint32_t consumed, status;
    Av1FrameResult *frame;
    size_t capacity;
} Av1Result;

typedef struct Av1Parser Av1Parser;
typedef enum Av1Status (*Av1FrameFn)(void *context, const Av1Parser *parser);

struct Av1Parser {
    Av1Sequence seq;
    Av1Frame frame;
    Av1Ref ref[8];
    /* Called with the parser's tile context before committing reference updates. */
    Av1FrameFn finish_frame;
    Av1FrameResult pending;
    uint32_t frame_number;
    uint16_t next_tile;
    uint8_t have_seq, have_frame;
};

typedef enum Av1Status (*Av1TileFn)(void *context, const Av1Parser *parser,
                                   unsigned tile, const uint8_t *data, size_t length,
                                   Av1FrameResult *result);

void av1_parser_init(Av1Parser *parser);
/* Low-overhead OBUs. An unsized OBU uses the rest of the supplied unit. */
enum Av1Status av1_parse(Av1Parser *parser, const uint8_t *data, size_t length,
                         Av1TileFn tile, void *context, Av1Result *result);
/* Annex B wraps temporal units, frame units, and individual OBUs in LEB128 sizes. */
enum Av1Status av1_parse_annex_b(Av1Parser *parser, const uint8_t *data, size_t length,
                                 Av1TileFn tile, void *context, Av1Result *result);

#ifdef __cplusplus
}
#endif
#endif
