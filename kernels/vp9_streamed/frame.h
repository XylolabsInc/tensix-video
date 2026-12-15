// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "vp9/vp9.h"

enum { SB_PIXELS=6144, SB_BLOCKS=384, STACK_BYTES=8192, PAGE=1024, INTER_PRED=10,
       INPUT_SLOT_PAGES=4, INPUT_RING_PAGES=2*INPUT_SLOT_PAGES, INPUT_STAGE_PAGES=1,
       REC_RING_SLOTS=16, REF_WIN_PAGES=16, REF_CHUNK_PAGES=6, REF_PHYSICAL_SLOTS=9,
       HALO_Y=8, HALO_X=16, ACTIVE_Y_STRIDE=128, ACTIVE_UV_STRIDE=64,
       ACTIVE_Y_BYTES=72*ACTIVE_Y_STRIDE, ACTIVE_UV_BYTES=40*ACTIVE_UV_STRIDE,
       ACTIVE_TILE_PAGES=(ACTIVE_Y_BYTES+2*ACTIVE_UV_BYTES)/PAGE,
       SB_TILE_PAGES=6, ROW_SB_PAGES=3, INTRA_ROW_BYTES=128,
       MAX_GRID_CORES=256, SB_COLS=(VP9_MAX_WIDTH+63)/64, SB_ROWS=(VP9_MAX_HEIGHT+63)/64 };
enum { LEFT=1, ABOVE=2, ABOVE_RIGHT=4 };

typedef struct {
    uint16_t x, y, offset, dc, ac, next;
    uint8_t plane, tx, kind, mode, edges, nonzero;
} Transform;
typedef struct { uint8_t width, height, tx, uv_tx, level, skip_inter; } FilterCell;

typedef struct __attribute__((aligned(16))) {
    uint16_t used, samples, motions;
    FilterCell filter[8][8];
    Vp9Block motion[64];
    Transform blocks[SB_BLOCKS];
    int16_t tokens[SB_PIXELS];
} Record;

typedef struct __attribute__((aligned(16))) {
    Vp9Frame frame;
    Vp9Picture refs[8];
    uint32_t status, columns, rows, tile_cols, wait_unit;
    uint32_t tc_lo[VP9_MAX_TILE_COLS], tc_hi[VP9_MAX_TILE_COLS];
} Picture;

typedef struct __attribute__((aligned(16))) {
    uint32_t begin, end, header, tile, adapt, waits, transfer, bools, tiles;
} EntropyTime;
typedef struct __attribute__((aligned(16))) {
    uint32_t begin, end, transform, intra, inter, fir, loop, waits, transfer, jobs;
} ReconTime;

typedef struct {
    Vp9 parser;
    Record outgoing;
    Vp9Block block;
    uint32_t sb_x, sb_y, active_block, any, epoch, col;
    uint32_t sent_seq[MAX_GRID_CORES];
} Entropy;

typedef struct {
    uint16_t raster, neighbor0, neighbor1;
    uint8_t band_offset, reserved;
} ScanStep;

typedef struct __attribute__((aligned(64))) {
    Vp9Probs defaults;
    uint8_t inv_map[255],partition[16][3],y[10][10][9],uv[10][9],pareto[256][8];
    uint16_t dc[256],ac[256],scan_offset[4][3];
    ScanStep scan[3*(16+64+256)+1024];
} StaticTables;

/* Compact header broadcast from rank 0 to tile-column parsers. */
typedef struct __attribute__((aligned(16))) {
    Vp9Frame frame;
    Vp9Probs probs;
    Vp9Parameters pending_params;
    Vp9Tile tiles[VP9_MAX_TILES];
    uint32_t tile_count, prev_width, prev_height;
    uint8_t prev_key, prev_intra, prev_show, motion_bank, seg_bank, reset_segment, seg_cleared;
} HeaderShare;

typedef struct __attribute__((aligned(64))) {
    StaticTables rom;
    Entropy entropy;
    HeaderShare share;
    Picture picture;
    EntropyTime et;
    ReconTime rt;
    uint32_t tile_count, entropy_cols, launch, column_done[VP9_MAX_TILE_COLS], ready;
    uint32_t rec_ready[REC_RING_SLOTS], rec_free[MAX_GRID_CORES][REC_RING_SLOTS];
    uint32_t reached[2][MAX_GRID_CORES], release[2];
    uint32_t wave_done[SB_COLS], above_lf_done[SB_COLS];
    uint8_t slots[8];
    uint8_t intra_left[3][64];
    FilterCell active_filter[8][8];
    Picture *active;
    Record *job;
    uint8_t *active_tile, *ref_win, *prev_sb, *right_edge_sb, *row_buf, *intra_above, *out_stage;
    uint32_t *profile_buf;
    uint32_t ref_tag[REF_WIN_PAGES];
    uint32_t ref_hand, frame_pages, sb_count, row_slots, max_sb_cols;
    uint32_t rank, workers, plane, sb_x, sb_y, cur_physical;
    Vp9Status status;
    uint16_t level[3][16][16], heads[SB_BLOCKS+1];
    uint8_t read_line[64] __attribute__((aligned(64)));
    /* Appended: REC_RING_SLOTS Record slots. */
} FrameWork;

void attach_tables(FrameWork *w);
void record_tile(FrameWork *w, unsigned index);
void send_record(FrameWork *w);
