// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include <stddef.h>
#include "../parser/h264.h"

constexpr unsigned PAGE = 1024;
constexpr unsigned TILE_BYTES = 4096;
constexpr unsigned STACK_BYTES = 12288;
constexpr unsigned MAX_MBS = 8160;
constexpr unsigned MAX_W = 128;
constexpr unsigned MAX_ROWS = 68;
constexpr unsigned MAX_WORKERS_CAP = 256;
constexpr unsigned MAX_ROW_SLOTS = MAX_ROWS;
constexpr unsigned SYNC_PAGES = 4;
constexpr unsigned MAX_SLICES = 256;
constexpr unsigned JOB_PAGES = 2;
constexpr unsigned SLICE_PAGES = 2;
constexpr unsigned PCM_BYTES = 384;
constexpr unsigned DPB_SLOTS = H264_REFS + 1;
constexpr unsigned REF_CACHE_PAGES = 32;
constexpr unsigned IN_WIN_PAGES = 32;
constexpr unsigned RBSP_WIN_PAGES = 64;
constexpr uint32_t H264_TIMEOUT = 100;
constexpr uint32_t WAIT_TIMEOUT_UNITS = 38085937u; // bounded wrap-safe cross-core wait limit

enum Op : unsigned {
    DcTransform, Residual4, Residual8Rows, Residual8Cols, Filter8,
    Angular4, Angular8, Angular16, PredictDc4, PredictDc8, PredictDc16, ChromaDc,
    Plane8, Plane16, Bypass4, Bypass8, Bypass16,
    Fir1, Fir2, Fir4, Fir8, Fir16,
    Diagonal1, Diagonal2, Diagonal4, Diagonal8, Diagonal16,
    Chroma1, Chroma2, Chroma4, Chroma8,
    InterDefault, InterWeighted, DeblockAxis
};

struct Display {
    uint32_t id, width, height;
    int32_t poc;
};

struct PictureTicks {
    uint32_t slice_parse, intra_recon, inter_recon, deblock, publish;
};

struct Result {
    uint32_t status, macroblocks, slices, batches, cabac, profile, picture_type;
    uint32_t i4, i8, i16, pcm, bypass, nonzero8, modes4, modes8, modes16, modes_chroma;
    uint32_t inter, bipred, weighted, filtered_edges, reference_count, stack_used, count;
    Display display[DPB_SLOTS];
    PictureTicks ticks;
    uint32_t active_workers;
    uint32_t total_ticks;
    uint32_t max_worker_ticks;
    uint32_t sum_worker_active_ticks;
    uint32_t sum_worker_wait_ticks;
};
static_assert(sizeof(Result) <= PAGE);

struct WorkerStats {
    uint32_t status, batches, i4, i8, i16, pcm, bypass, nonzero8;
    uint32_t modes4, modes8, modes16, modes_chroma;
    uint32_t inter, bipred, weighted, filtered_edges, stack_used;
    uint32_t intra_ticks, inter_ticks, deblock_ticks, wait_ticks, total_ticks;
    uint32_t rows_done;
};
static_assert(sizeof(WorkerStats) <= PAGE);

struct SavedPicture {
    uint32_t id;
    int32_t poc;
    uint16_t cols, rows, crop[4];
    bool pending;
};

struct Stream {
    H264Params params;
    H264Dpb dpb;
    SavedPicture slot[DPB_SLOTS];
    uint32_t next_id;
};

struct FilterMb {
    uint32_t slice_start;
    uint8_t qp[3], mode;
    int8_t alpha, beta;
};

struct SyncPage {
    uint32_t go;                       // (ep << 16) | mode (1=pic, 0=noop/flush)
    uint32_t abort;                    // ep on error/timeout
    uint32_t row_parsed[MAX_ROW_SLOTS];
    uint32_t row_recon[MAX_ROW_SLOTS];
    uint32_t row_deblock[MAX_ROW_SLOTS];
    uint32_t row_bot_done[MAX_ROW_SLOTS];
    uint32_t worker_done[MAX_WORKERS_CAP];
    uint32_t worker_err[MAX_WORKERS_CAP];
};
static_assert(sizeof(SyncPage) <= SYNC_PAGES * PAGE);

struct PicHeader {
    uint32_t epoch, width_mbs, height_mbs, capacity, dst_slot;
    uint32_t y_row_pages, c_row_pages, row_motion_pages;
    uint32_t pixel_pages, motion_pages, active_workers;
    int32_t poc;
    uint8_t _page_pad[PAGE - 48];
};
static_assert(sizeof(PicHeader) == PAGE);

struct SliceJob {
    uint32_t first_mb;
    int32_t poc;
    uint8_t type, deblock, weighted_p, weighted_b;
    uint8_t constrained_intra, bypass, weight_denom[2];
    int8_t alpha_offset, beta_offset, chroma_qp[2];
    uint8_t ref_long[2][H264_LIST_REFS];
    uint8_t reference_slot[2][H264_LIST_REFS];
    int32_t ref_poc[2][H264_LIST_REFS];
    H264Weight weight[2][H264_LIST_REFS];
    H264Scaling scaling;
    uint8_t _page_pad[SLICE_PAGES * PAGE - 1396];
};
static_assert(sizeof(SliceJob) == SLICE_PAGES * PAGE);

struct MbJob {
    uint32_t addr;
    uint16_t slice_idx;
    uint8_t pages_used;
    uint8_t res_mode;
    FilterMb filter;
    H264Mb mb;
    union {
        int16_t level[H264_COEFFICIENTS];
        uint8_t pcm[H264_PCM_SAMPLES];
    } data;
    uint8_t _page_pad[JOB_PAGES * PAGE - 1140];
};
static_assert(offsetof(MbJob, data) <= PAGE);
static_assert(sizeof(MbJob) == JOB_PAGES * PAGE);

// 32-byte aligned per-MB unfiltered bottom border for Intra prediction (16 Y + 8 U + 8 V)
struct ReconBorder {
    uint8_t y[16];
    uint8_t u[8];
    uint8_t v[8];
};
static_assert(sizeof(ReconBorder) == 32);

// 32-byte aligned per-MB deblock bottom 4-row border (64 Y + 32 U + 32 V + FilterMb + pad)
struct DeblockBorder {
    uint8_t y[64];  // 4 rows x 16 cols
    uint8_t u[32];  // 4 rows x 8 cols
    uint8_t v[32];  // 4 rows x 8 cols
    FilterMb filter;
    uint8_t pad[20];
};
static_assert(sizeof(DeblockBorder) == 160);

struct ParserWork {
    Stream* stream;
    SyncPage* sync;
    H264Picture picture;
    H264Mb *mb_rows[2], *colocated;
    H264Slice first, slice;
    H264SliceState state;
    H264Lists lists;
    Result* result;
    uint8_t *in_win, *rbsp_win, *out_page, *row_stage;
    uint32_t in_win_page, rbsp_win_page, input_bytes, rbsp_bytes;
    unsigned capacity, max_width, pixel_pages, motion_pages;
    unsigned y_row_pages, c_row_pages, row_motion_pages, dst_slot;
    unsigned epoch, active_workers, cur_slice_idx;
    unsigned grid_x, num_workers, parser_rank, row_slots;
    int col_slot, col_row;
    bool picture_started, aborted, has_pending;
    unsigned pending_wid, pending_slot, pending_col, mb_job_idx;
    unsigned emit_mx, emit_my, emit_wid, emit_slot;
    uint64_t worker_sync_noc[MAX_WORKERS_CAP];
    unsigned reference_slot[2][H264_LIST_REFS];
    alignas(64) PicHeader pic_hdr;
    alignas(64) SliceJob slice_job;
    alignas(64) MbJob mb_job[2];
};

struct WorkerWork {
    SyncPage* sync;
    uint32_t comm_addr;
    unsigned rank, wid, epoch;
    unsigned grid_x, num_workers, parser_rank;
    unsigned max_width, pixel_pages, motion_pages;
    unsigned y_row_pages, c_row_pages, row_motion_pages;
    unsigned dst_slot, active_workers, address, mx, my;
    uint64_t next_comm_noc, next_sync_noc, prev_comm_noc, prev_sync_noc;
    unsigned top_recon_off, top_deblock_off, bot3_off;
    unsigned top_recon_slot_bytes, top_deblock_slot_bytes, bot3_bytes;
    uint32_t cur_slice_idx;
    H264Picture picture;
    H264Mb* mb_rows[2];
    FilterMb* filter_rows[2];
    uint8_t* plane[3];
    uint8_t* cache;
    uint32_t cache_page[REF_CACHE_PAGES];
    WorkerStats* result;
    alignas(64) PicHeader pic_hdr;
    alignas(64) SliceJob slice;
    alignas(64) MbJob mb_job;
    alignas(64) ReconBorder recon_tx;
    alignas(64) DeblockBorder deblock_tx;
    uint8_t* bot3_tx;
    int32_t residue[PCM_BYTES];
    int32_t prediction[2][2][PCM_BYTES];
    int32_t diagonal[2][16][36];
};

// Runtime argument indices for Parser (writer.cpp, parser core)
enum ParserArg : unsigned {
    P_Input, P_Pixels, P_Motion, P_Metadata, P_State, P_Rbsp, P_Jobs, P_Slices, P_Sync,
    P_InputBytes, P_Initialize, P_Capacity, P_InputPages, P_PixelPages, P_MotionPages,
    P_ArenaPages, P_WidthMbs, P_Epoch, P_GridX, P_NumWorkers, P_ParserRank, P_RowSlots, P_Output0
};

// Runtime argument indices for Worker (reader.cpp, worker cores)
enum WorkerArg : unsigned {
    W_Program, W_Pixels, W_Motion, W_Metadata, W_Jobs, W_Slices, W_Sync, W_Comm,
    W_Rank, W_MaxWidth, W_PixelPages, W_MotionPages, W_ArenaPages, W_Epoch,
    W_TopReconOff, W_TopDeblockOff, W_Bot3Off, W_TopReconSlotBytes, W_TopDeblockSlotBytes, W_Bot3Bytes,
    W_GridX, W_NumWorkers, W_ParserRank
};

static inline unsigned pages(unsigned n) { return (n + PAGE - 1) / PAGE; }
static inline unsigned align64(unsigned n) { return (n + 63u) & ~63u; }
static inline bool is_intra(const H264Mb& mb) { return mb.kind <= H264_PCM; }
static inline unsigned quad(unsigned raster) { return ((raster >> 2) & 2) | ((raster >> 1) & 1); }
static inline int clamp(int value, int low, int high) {
    return value < low ? low : value > high ? high : value;
}

static inline unsigned luma_raster(unsigned scan) {
    return (scan & 1) + ((scan & 4) >> 1) + ((scan & 2) << 1) + (scan & 8);
}

static inline unsigned plane_offset(unsigned plane) {
    return plane ? 256 + 64 * (plane - 1) : 0;
}

static inline unsigned size_op(unsigned n) { return n == 4 ? 0 : n == 8 ? 1 : 2; }
