// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef VP9_PARSE_H
#define VP9_PARSE_H

#include <stdint.h>

/* Override the coded picture bounds when building for a smaller target. */
#ifndef VP9_MAX_WIDTH
#define VP9_MAX_WIDTH 4096
#endif
#ifndef VP9_MAX_HEIGHT
#define VP9_MAX_HEIGHT 2304
#endif
#if VP9_MAX_WIDTH < 1 || VP9_MAX_WIDTH > 65535 || VP9_MAX_HEIGHT < 1 || VP9_MAX_HEIGHT > 8192
#error Unsupported parser capacity
#endif

#define VP9_MI_COLS ((VP9_MAX_WIDTH + 7) / 8)
#define VP9_MI_ROWS ((VP9_MAX_HEIGHT + 7) / 8)
#define VP9_PAD_COLS (64 * 8)
#define VP9_MAX_TILE_COLS 16
#define VP9_MAX_TILES (4 * VP9_MAX_TILE_COLS)
#define VP9_MAX_SB_COUNT 2304
#define VP9_MAX_SUBFRAMES 8

typedef enum {
    VP9_OK, VP9_PENDING, VP9_ORDER, VP9_HEADER, VP9_PROFILE, VP9_CAPACITY,
    VP9_REFERENCE, VP9_TILE_SIZE, VP9_BOOL_MARKER, VP9_BOOL_OVERRUN,
    VP9_PADDING, VP9_SYNTAX, VP9_SUPERFRAME
} Vp9Status;

/* Fetch a contiguous byte window starting at offset within [0, limit).
 * Returns the number of valid bytes at *ptr, or 0 on EOF or read timeout. */
typedef uint32_t (*Vp9Fetch)(void *user, uint32_t offset, uint32_t limit,
                             const uint8_t **ptr);

typedef struct {
    Vp9Fetch fetch;
    void *user;
} Vp9Input;

typedef struct {
    const uint8_t *next, *end;
    uint32_t range, value, calls;
    int32_t buffered;
    Vp9Status status;
    uint64_t nonzero_padding_bits;
    uint32_t cursor, limit;
    const Vp9Input *input;
} Vp9Bool;

Vp9Status vp9_bool_init(Vp9Bool *b, const uint8_t *buf, uint32_t len);
Vp9Status vp9_bool_init_stream(Vp9Bool *b, const Vp9Input *input,
                               uint32_t offset, uint32_t len);
uint32_t vp9_read_bool(Vp9Bool *b, uint32_t probability);
uint32_t vp9_read_literal(Vp9Bool *b, unsigned bits);
Vp9Status vp9_bool_exit(Vp9Bool *b, uint64_t *padding_bits);

typedef struct {
    int16_t row, col; /* Eighth-pixel units. */
} Vp9Mv;

typedef struct {
    uint32_t width, height, render_width, render_height;
    uint8_t color_space, full_range;
} Vp9Picture;

typedef struct {
    Vp9Picture picture;
    uint32_t mi_rows, mi_cols;
    uint8_t key, intra, show, existing, existing_slot, error_resilient;
    uint8_t parallel, refresh_context, reset_context, context, refresh_refs;
    uint8_t ref_slot[3], sign_bias[4], high_precision_mv, use_prev_mvs;
    uint8_t filter, tx_mode, reference_mode, fixed_ref, variable_ref[2];
    uint8_t tile_rows_log2, tile_cols_log2, base_q, lossless;
    int8_t delta_q[3];
    uint8_t loop_level, loop_sharpness, loop_delta_enabled;
    uint8_t seg_enabled, seg_update_map, seg_temporal, seg_update_data;
    uint8_t seg_tree[7], seg_pred[3];
    uint32_t uncompressed_bytes, compressed_bytes;
    uint8_t segment_features;
} Vp9Frame;

typedef struct {
    const uint8_t *buf;
    uint32_t size, row_start, row_end, col_start, col_end;
    uint32_t bools, blocks, nonzero_tokens, consumed;
    uint64_t padding_bits, nonzero_padding_bits;
    Vp9Status status;
    uint32_t offset;
} Vp9Tile;

typedef struct {
    uint32_t tile, mi_row, mi_col;
    uint8_t log2_mi_size, partition;
} Vp9Partition;

typedef struct {
    uint32_t tile, mi_row, mi_col;
    uint8_t width, height, segment, segment_predicted, skip, tx_size, inter;
    uint8_t y_mode[4], uv_mode, ref[2], filter, use_hp[4];
    Vp9Mv mv[4][2];
} Vp9Block;

typedef struct {
    uint32_t tile, plane, x4, y4;
    uint16_t scan_index, raster_position;
    int16_t value;
    uint8_t tx_size, tx_type, band, context, eob;
} Vp9Token;

typedef struct {
    uint32_t tile, plane, x4, y4;
    uint16_t eob;
    uint8_t tx_size, tx_type;
} Vp9Transform;

typedef struct {
    uint32_t index, size;
    Vp9Status status;
} Vp9FrameDone;

typedef enum {
    VP9_EVENT_FRAME, VP9_EVENT_PARTITION, VP9_EVENT_BLOCK, VP9_EVENT_TOKEN,
    VP9_EVENT_TRANSFORM, VP9_EVENT_FRAME_DONE
} Vp9Event;

/* Events are borrowed for the duration of the callback. Tile calls may emit
 * concurrently, so give each worker a separate callback context or synchronize it. */
typedef void (*Vp9Emit)(void *user, Vp9Event event, const void *record);

typedef struct {
    uint8_t coef[4][2][2][6][6][3];
    uint8_t skip[3], tx[4][2][3];
    uint8_t partition[16][3], y_mode[4][9], uv_mode[10][9];
    uint8_t inter_mode[7][3], filter[4][2], is_inter[4];
    uint8_t comp_mode[5], single_ref[5][2], comp_ref[5];
    uint8_t mv_joint[3], mv_sign[2], mv_class[2][10], mv_class0[2];
    uint8_t mv_bits[2][10], mv_class0_fr[2][2][3], mv_fr[2][3];
    uint8_t mv_class0_hp[2], mv_hp[2];
} Vp9Probs;

typedef struct __attribute__((aligned(16))) {
    uint32_t branch[sizeof(Vp9Probs)][2];
} Vp9Counts;

typedef struct {
    Vp9Mv mv[2];
    uint8_t ref[2];
} Vp9Motion;

typedef struct {
    Vp9Mv mv[4][2];
    uint8_t mode[4], ref[2], skip, tx, filter;
} Vp9Neighbor;

typedef struct {
    int8_t loop_ref_delta[4], loop_mode_delta[2];
    uint8_t seg_absolute, feature_enabled[8][4];
    int16_t feature[8][4];
} Vp9Parameters;

typedef struct Vp9 Vp9;

/* Load/store per-SB motion and segment maps from DRAM. */
typedef struct {
    void (*load_sb)(void *user, Vp9 *s, uint32_t sb_id);
    void (*store_sb)(void *user, Vp9 *s, uint32_t sb_id);
    void *user;
} Vp9MotionIO;

struct Vp9 {
    Vp9Frame frame;
    Vp9Probs probs, saved[4];
    Vp9Picture refs[8];
    uint32_t prev_width, prev_height;
    uint8_t prev_key, prev_intra, prev_show, motion_bank, active;
    uint8_t contexts_valid, reset_contexts, seg_bank, reset_segment, seg_cleared;
    Vp9Parameters params, pending_params;

    Vp9Motion prev_motion_sb[8][8] __attribute__((aligned(16)));
    Vp9Motion cur_motion_sb[8][8] __attribute__((aligned(16)));
    uint8_t prev_seg_sb[8][8] __attribute__((aligned(16)));
    uint8_t cur_seg_sb[8][8] __attribute__((aligned(16)));

    Vp9Neighbor above[3][VP9_PAD_COLS];
    Vp9Neighbor above_left[3][3];
    Vp9Neighbor sb_neighbors[8][11];
    uint8_t above_partition[VP9_PAD_COLS], above_seg[VP9_PAD_COLS];
    uint8_t above_nonzero[3][2 * VP9_PAD_COLS];
    Vp9Counts counts;
    Vp9Tile tiles[VP9_MAX_TILES];
    uint32_t tile_count, header_bools, packet_padding_bytes, sb_row, sb_col, above_origin;
    const Vp9Input *input;
    const Vp9MotionIO *motion_io;
    uint64_t header_padding_bits, header_nonzero_padding_bits, packet_nonzero_padding_bits;
};

void vp9_init(Vp9 *s);

/* The coded frame remains borrowed through end_frame. Finish any running
 * tile calls before ending or replacing a failed frame. */
Vp9Status vp9_begin_frame(Vp9 *s, const uint8_t *buf, uint32_t len,
                          Vp9Emit emit, void *user);
/* Different columns may run simultaneously. Synchronize completion of
 * the tile directly above before starting a lower tile in that column. */
Vp9Status vp9_decode_tile(Vp9 *s, unsigned index, Vp9Emit emit, void *user);
Vp9Status vp9_end_frame(Vp9 *s);
Vp9Status vp9_parse_frame(Vp9 *s, const uint8_t *buf, uint32_t len,
                          Vp9Emit emit, void *user);

/* Parse a whole container payload, including an optional superframe index.
 * Each coded frame ends with FRAME_DONE. The return value is the first error,
 * and any later indexed frames are still visited. */
Vp9Status vp9_parse_packet(Vp9 *s, const uint8_t *buf, uint32_t len,
                           Vp9Emit emit, void *user);
/* Use a separate state for a header-only walk. This advances frame and
 * reference metadata without reading any tile syntax. */
Vp9Status vp9_scan_packet(Vp9 *s, const uint8_t *buf, uint32_t len,
                          Vp9Emit emit, void *user);

#endif
