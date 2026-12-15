// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_MULTI_H
#define AV1_MULTI_H

#include "intra_records.h"

enum {
    AV1_MAX_TILES = 16,
    AV1_MAX_SBS = 64,
    AV1_SB_FLAG_NEEDS_ABOVE = 1u << 16,
    AV1_WAVE_TAG_BASE = 0xA15B0000u,
    AV1_LOOP_TAG_BASE = 0xA1F00000u
};

/* Page 0 of sb_dir_dram: tile headers and superblock grid metadata (736 B <= 4096 B). */
typedef struct {
    uint32_t magic;
    uint32_t num_tiles;
    uint32_t sb_cols;
    uint32_t sb_rows;
    uint32_t sb_mi;
    uint32_t total_sbs;
    uint32_t intrabc;
    uint32_t pad;
    Av1ReconTile tiles[AV1_MAX_TILES];
} Av1SbDirPage0;

/* Page 1 of sb_dir_dram: per-superblock event stream index (64 * 12 = 768 B <= 4096 B). */
typedef struct {
    uint32_t start_word;
    uint32_t word_count;
    uint32_t tile_idx;
} Av1SbDirEntry;

/* One 4 KB page per superblock in wave_sync_dram (392 B <= 4096 B). */
typedef struct {
    uint32_t tag;
    uint32_t pad;
    uint8_t y[128];
    uint8_t u[64];
    uint8_t v[64];
    uint8_t modes[2][2][32];
} Av1WaveSync;

/* One 4 KB page per worker in worker_done_dram (88 B <= 4096 B). */
typedef struct {
    uint32_t tag;
    uint32_t status;
    uint32_t recon_cycles;
    uint32_t stack_used;
    uint32_t width, height, stride, rows, picture_bytes, monochrome;
    uint32_t counts_blocks, counts_transforms;
    uint32_t inter_counts[10];
} Av1WorkerDone;

/* One 4 KB page per core in loop_sync_dram (72 B <= 4096 B). */
typedef struct {
    uint32_t tag;
    uint32_t status;
    uint32_t cycles[4];
    uint32_t stack_used;
    uint32_t pad;
    uint32_t counts[10];
} Av1LoopSync;

#endif
