// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "parser/hevc.h"

constexpr unsigned PAGE = 1024;
constexpr unsigned CACHE_PAGES = 4;
constexpr unsigned CACHE_BYTES = CACHE_PAGES * PAGE;
constexpr unsigned TILE_BYTES = 4096;
constexpr unsigned STACK_BYTES = 8192;
constexpr unsigned MAX_WIDTH = 2048;
constexpr unsigned MAX_BLOCKS = 384;
constexpr unsigned CTU_SAMPLES = 64 * 64 * 3 / 2;
constexpr unsigned MAX_REFS = CTU_SAMPLES + MAX_BLOCKS;
constexpr unsigned DPB_SLOTS = HEVC_REFS + 2;
constexpr unsigned MAX_PUS = 256;
constexpr unsigned MAX_CTU_BYTES = 6 * PAGE;

constexpr unsigned pages(unsigned bytes) { return (bytes + PAGE - 1) / PAGE; }

enum Op {
    Dequant = 0, DequantSkip = 6, Angular = 12, Axis = 18, DcRecon = 24,
    RefWeak = 30, RefStrong = 36, Pcm = 42, DcAverage = 48, SmoothTest = 52,
    Dct4 = 53, Dst4 = 54, Dct8 = 55, Planar = 61,
    Fir = 65, Average = 73, Weight = 79, AddResidual = 85,
    DeblockY = 91, DeblockC = 92, SaoBand = 97, SaoEdge = 103, Fir4 = 109,
};

enum BlockFlag { Coded = 1, Skip = 2, Bypass = 4, Raw = 8, Inter = 16 };
enum ResultFlag { StreamedFlag = 1u << 31 };
enum RefFilter { Unfiltered, Weak, Strong };
enum CellFlag { TuLeft = 1, TuTop = 2, PuLeft = 4, PuTop = 8, YResidual = 16, KeepSample = 32 };
enum SlotReference { Unused, ShortTerm, LongTerm };

struct Block {
    uint16_t x, y, sample, refs, level, left, top;
    uint8_t log2, plane, flags, qp, mode, filter, dc, corner;
    unsigned side() const { return 1u << log2; }
};

struct PictureInfo {
    uint16_t width, height, crop[4];
    uint8_t ctb, slot, reference, pending;
    int32_t poc;
    uint32_t latency;
};
static_assert(sizeof(PictureInfo) == 24);

struct alignas(PAGE) StreamState {
    HevcParams params;
    HevcPoc poc;
    PictureInfo dpb[DPB_SLOTS];
};

struct Result {
    uint32_t status, width, height, ctb, cols, rows, output_rows, crop[4];
    uint32_t ctus, written, slices, dependent, batches, work_bytes, stack_used, ring_bytes;
    uint32_t flags, cus, tus, pcm, bypass, skip, qp_changed, weak, strong;
    uint32_t coded[4], modes_lo, modes_hi, chroma_modes, nal, cabac_bit;
    uint32_t out_count, type, poc, pus, amp, bi, weighted, tmvp_hits;
    uint32_t db_y, db_c, sao_band, sao_edge, pictures, slot, filters, merges;
    PictureInfo output[DPB_SLOTS];
    uint32_t active_workers;
    uint64_t parse_ticks, total_ticks, worker_ticks;
    uint32_t ctus_done;
};

struct FilterCell {
    HevcMotion motion;
    uint8_t flags, qp, intra;
};

struct FilterMeta {
    uint32_t slice, ts, tile;
    HevcSao sao;
    int8_t beta, tc, chroma_offset[2];
    uint8_t deblock_off, across_slices, across_tiles;
    FilterCell cell[256];
};

struct FilterBank {
    alignas(PAGE) FilterMeta meta;
    alignas(PAGE) uint8_t pixels[MAX_CTU_BYTES];
};

struct MotionBank {
    alignas(PAGE) HevcMotion records[PAGE / sizeof(HevcMotion)];
};

struct PixelBank {
    alignas(PAGE) uint8_t pixels[MAX_CTU_BYTES];
};

struct alignas(PAGE) ReconConfig {
    HevcScaling scaling;
    uint8_t scaling_enabled, smooth, pcm_depth[2];
};

struct alignas(PAGE) CtuRecord {
    unsigned block_count, pu_count, sample_count, ref_count, last_level, weighted;
    uint8_t has_intra, needs_above;
    uint8_t ref_slot[2][HEVC_REFS], denom[2];
    HevcWeight weight[2][HEVC_REFS];
    alignas(PAGE) Block blocks[MAX_BLOCKS];
    alignas(PAGE) int16_t samples[CTU_SAMPLES];
    alignas(PAGE) HevcPu pus[MAX_PUS];
};

struct Common {
    Result* result;
    uint32_t pixel_pages, max_ctus;
    uint32_t scratch_address, motion_address, slots[DPB_SLOTS];
    unsigned ctu_bytes, slot, meta_ctu_pages;
    CtuRecord record;
    ReconConfig config;
};

struct ParserWork : Common {
    StreamState stream;
    HevcSlice slice, previous;
    HevcJob job;
    HevcPicture picture;
    HevcDpb parser_dpb;
    HevcEntries entries;
    HevcSync wavefront, dependent;
    HevcSource ebsp_src, rbsp_src;
    uint8_t* ring;
    uint32_t input_address, input_size, rbsp_pages, launched;
    uint32_t limit_width, limit_height, ring_capacity, emitted;
    unsigned next_ts, wavefront_rs, cell_stride, motion_key, saw_parameters, cu_start;
    unsigned tb[3];
    int16_t owner[MAX_BLOCKS];
    MotionBank motion_read, motion_write;
    alignas(PAGE) uint8_t ebsp_cache[CACHE_BYTES];
    alignas(PAGE) uint8_t rbsp_cache[CACHE_BYTES];
    alignas(PAGE) FilterMeta meta;
    alignas(PAGE) uint8_t counter_page[PAGE];
};

struct Work : Common {
    uint8_t* current;
    unsigned rs, ref_key[4], intra_key[4];
    uint8_t refs[MAX_REFS], filtered[MAX_REFS];
    uint16_t batch[MAX_BLOCKS];
    FilterBank loop[9];
    PixelBank reconstructed;
    uint8_t input_samples[71 * 71];
    int16_t intermediate[64 * 71];
    int32_t pred[2][64 * 64];
};

static_assert(sizeof(Result) < PAGE);
static_assert(offsetof(Result, output) == 53 * sizeof(uint32_t));
static_assert(offsetof(Result, active_workers) == 53 * sizeof(uint32_t) + DPB_SLOTS * sizeof(PictureInfo));
static_assert(offsetof(Result, parse_ticks) == offsetof(Result, active_workers) + 4);
