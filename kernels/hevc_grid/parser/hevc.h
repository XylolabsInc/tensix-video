// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef HEVC_PARSE_H
#define HEVC_PARSE_H

#include <stddef.h>
#include <stdint.h>

#define HEVC_REFS 16
#define HEVC_RPS_SETS 64
#define HEVC_LT_SPS 32
#define HEVC_TILE_LIMIT 64
#define HEVC_CONTEXTS 155
#define HEVC_NO_CTU UINT32_MAX

typedef enum {
    HEVC_OK, HEVC_END, HEVC_INVALID, HEVC_SPACE, HEVC_MISSING,
    HEVC_PROFILE, HEVC_BIT_DEPTH, HEVC_CHROMA, HEVC_EXTENSION,
    HEVC_MULTILAYER, HEVC_REFERENCE, HEVC_ORDER, HEVC_TIMEOUT
} HevcStatus;

typedef struct {
    const uint8_t *buf;
    uint32_t win_start, win_end;
    void (*fetch)(void *ctx, uint32_t offset, const uint8_t **ptr,
                  uint32_t *win_start, uint32_t *win_end);
    void *ctx;
} HevcSource;

typedef struct {
    uint32_t ebsp_off;
    uint32_t size;
    uint8_t type, temporal_id;
} HevcNal;

typedef struct {
    HevcSource *src;
    uint32_t base, size, pos;
    HevcStatus error;
} HevcBits;

typedef struct {
    uint32_t compatibility, constraints_hi;
    uint16_t constraints_lo;
    uint8_t profile_space, profile, tier, level;
} HevcPtl;

typedef struct {
    uint32_t buffering[7], reorder[7], latency[7];
    HevcPtl ptl[7]; /* General then explicitly signaled sublayers. */
    uint8_t valid, sublayers, nesting;
} HevcVps;

typedef struct {
    int32_t delta[HEVC_REFS];
    uint8_t used[HEVC_REFS], negative, count;
} HevcRps;

/* Weight matrices use raster order. 16x16 and 32x32 store their 8x8 bases. */
typedef struct {
    uint8_t coeff[4][6][64], dc[2][6];
} HevcScaling;

typedef struct {
    HevcPtl ptl[7];
    HevcScaling scaling;
    HevcRps rps[HEVC_RPS_SETS];
    uint16_t lt_lsb[HEVC_LT_SPS];
    uint8_t lt_used[HEVC_LT_SPS];
    uint32_t width, height, crop[4], cols, rows;
    uint32_t buffering[7], reorder[7], latency[7];
    uint8_t valid, vps_id, sublayers, nesting, poc_bits, min_cb, ctb;
    uint8_t min_tb, max_tb, intra_depth, inter_depth, scaling_enabled, scaling_present;
    uint8_t amp, sao, pcm, pcm_depth[2], min_pcm, max_pcm, pcm_no_filter;
    uint8_t rps_count, lt_present, lt_count, tmvp, smooth;
} HevcSps;

typedef struct {
    HevcScaling scaling;
    uint32_t col_width[HEVC_TILE_LIMIT - 1], row_height[HEVC_TILE_LIMIT - 1];
    uint8_t valid, sps_id, dependent, output, extras, sign_hide, cabac_init;
    uint8_t refs[2], constrained_intra, transform_skip, qp_delta, qp_depth;
    uint8_t chroma_offsets, weighted_p, weighted_b, bypass, tiles, wpp;
    uint8_t cols, rows, uniform, filter_tiles, filter_slices, deblock_override, deblock_off;
    uint8_t scaling_present, list_modify, merge_level, header_extension;
    int8_t qp, chroma_qp[2], beta, tc;
} HevcPps;

typedef struct {
    HevcVps vps[16];
    HevcSps sps[16];
    HevcPps pps[64];
} HevcParams;

typedef struct {
    uint32_t cycle;
    uint16_t lsb;
    uint8_t used, msb_present;
} HevcLongRef;

typedef struct {
    int32_t poc;
    uint8_t long_term;
} HevcReference;

typedef struct {
    int16_t weight[3], offset[3];
} HevcWeight;

enum { HEVC_B, HEVC_P, HEVC_I };

typedef struct {
    const HevcSps *sps;
    const HevcPps *pps;
    HevcRps rps;
    HevcLongRef lt[HEVC_REFS];
    HevcReference list[2][HEVC_REFS];
    HevcReference keep[HEVC_REFS];
    HevcWeight weight[2][HEVC_REFS];
    uint32_t col[HEVC_TILE_LIMIT + 1], row[HEVC_TILE_LIMIT + 1];
    uint32_t address, independent_address, poc_lsb, entry_count, entry_bit;
    uint32_t data_byte;
    int32_t poc;
    uint8_t type, nal_type, temporal_id, first, dependent, no_output_prior, no_rasl_output, output;
    uint8_t lt_count, refs[2], list_modified[2], list_entry[2][HEVC_REFS];
    uint8_t tmvp, col_list, col_index, sao[2], mvd_l1_zero, cabac_init, max_merge;
    uint8_t denom[2], deblock_off, filter_slices, offset_bits, keep_count;
    int8_t qp, chroma_qp[2], beta, tc;
} HevcSlice;

typedef struct {
    int16_t x[2], y[2]; /* Quarter-luma-sample units. */
    int32_t poc[2];
    uint8_t used, long_term; /* List masks. */
} HevcMotion;

typedef struct {
    /* Raster 16x16 grid, one entry at each grid origin. A synthetic unavailable
     * reference has no motion grid and supplies no temporal candidate.
     */
    const HevcMotion *motion;
    uint32_t width, height;
    int32_t poc;
    uint8_t slot;
} HevcRefPic;

typedef struct {
    HevcRefPic picture[HEVC_REFS];
    uint8_t count;
} HevcDpb;

typedef struct {
    int32_t prev_tid0;
    uint8_t have_prev, after_eos, no_rasl_output;
} HevcPoc;

typedef struct {
    uint8_t type[3], band[3], eo[3], merge; /* Type 0 off, 1 band, 2 edge. */
    int8_t offset[3][4];
} HevcSao;

typedef struct {
    HevcMotion motion;
    int8_t ref[2];
    uint8_t ready, depth, skip, intra, mode, qp;
} HevcCell;

typedef struct {
    uint32_t slice_tag;
    HevcSao sao;
} HevcCtu;

/* Zero these arrays at picture start. Cells use a 4x4 luma grid. */
typedef struct {
    HevcCell *cell;
    HevcCtu *ctu;
    uint32_t cell_count, ctu_count;
} HevcPicture;

enum { HEVC_INTER, HEVC_INTRA, HEVC_SKIP };
enum {
    HEVC_2Nx2N, HEVC_2NxN, HEVC_Nx2N, HEVC_NxN,
    HEVC_2NxnU, HEVC_2NxnD, HEVC_nLx2N, HEVC_nRx2N
};

typedef struct {
    HevcMotion motion;
    uint16_t x, y;
    uint8_t width, height;
    int16_t mvd[2][2];
    int8_t ref[2];
    uint8_t merge, merge_index, mvp[2], luma_mode, chroma_mode;
} HevcPu;

typedef struct {
    HevcPu pu[4];
    uint32_t x, y;
    uint8_t log2_size, pred, part, pu_count, qp, pcm, bypass, root_cbf;
} HevcCu;

typedef struct {
    uint32_t x, y; /* Luma coordinates including for chroma blocks. */
    uint8_t component, log2_size, cbf, transform_skip, qp;
} HevcTb;

typedef struct {
    uint32_t x, y;
    uint8_t log2_size, components, cbf, intra; /* Bit 0 Y, bit 1 Cb, bit 2 Cr. */
} HevcTu;

typedef struct {
    void *opaque;
    void (*cu)(void *, const HevcCu *);
    void (*tu)(void *, const HevcTu *);
    /* Called for each coded block. Levels are signed and in raster order. */
    void (*tb)(void *, const HevcTb *, const int16_t *levels);
    void (*pcm)(void *, const HevcCu *, const uint8_t *samples);
    void (*sao)(void *, uint32_t ctu_address, const HevcSao *);
    const HevcMotion *(*motion)(void *, const HevcRefPic *, unsigned x, unsigned y);
} HevcSink;

typedef struct {
    HevcBits bits;
    uint64_t bins;
    uint32_t range, offset;
    uint8_t model[HEVC_CONTEXTS];
} HevcCabac;

typedef struct {
    uint8_t model[HEVC_CONTEXTS];
    uint8_t qp;
} HevcSync;

typedef struct {
    uint32_t data_off;
    uint32_t size, first_ts, limit_ts;
    uint8_t last;
} HevcSubstream;

typedef struct {
    HevcSource *ebsp;
    const HevcNal *nal;
    const HevcSlice *slice;
    HevcBits offsets;
    uint32_t ebsp_pos, rbsp_pos, rbsp_size, index, next_ts;
    unsigned zeros;
} HevcEntries;

typedef struct {
    HevcCabac cabac;
    const HevcSlice *slice;
    const HevcDpb *dpb;
    const HevcRefPic *collocated;
    HevcPicture picture;
    HevcSink sink;
    HevcSubstream stream;
    uint32_t next_ts, independent_ts, rs, x0, y0, row_start, row_end, tile_top;
    uint32_t qg_x, qg_y;
    uint64_t pcm_bits;
    uint32_t ctus;
    uint8_t qp, qg_prev, qg_pred, qg_coded, done, low_delay;
    int8_t qg_delta;
    int16_t levels[32 * 32];
    uint8_t pcm[32 * 32 * 3 / 2];
} HevcJob;

HevcStatus hevc_annex_b(HevcSource *ebsp, uint32_t size, uint32_t *cursor, HevcNal *nal);
HevcStatus hevc_rbsp_paged(HevcSource *ebsp, const HevcNal *nal, uint8_t *stage,
                           uint32_t stage_cap, void (*flush)(void *, uint32_t, uint32_t),
                           void *wctx, uint32_t capacity, uint32_t *size);
HevcStatus hevc_parameter_set(HevcParams *params, unsigned type, HevcSource *rbsp, uint32_t size);
HevcStatus hevc_slice_header(const HevcParams *params, const HevcNal *nal,
                            HevcSource *rbsp, uint32_t size, const HevcSlice *previous,
                            HevcSlice *slice);
HevcStatus hevc_poc(HevcPoc *state, HevcSlice *slice);
HevcStatus hevc_lists(const HevcDpb *dpb, HevcSlice *slice);
uint32_t hevc_rs_to_ts(const HevcSlice *slice, uint32_t rs);
uint32_t hevc_ts_to_rs(const HevcSlice *slice, uint32_t ts);
HevcStatus hevc_entries_init(HevcEntries *, HevcSource *ebsp, const HevcNal *,
                             const HevcSlice *, HevcSource *rbsp, uint32_t size);
HevcStatus hevc_entry_next(HevcEntries *, HevcSubstream *);

/* A non-sentinel result requires the snapshot from this raster CTU address.
 * A dependent segment starting elsewhere in a tile row uses its predecessor's
 * final snapshot. The caller publishes and orders all shared picture data.
 */
uint32_t hevc_wpp_source(const HevcSlice *, uint32_t first_ts);
HevcStatus hevc_job_start(HevcJob *, const HevcSlice *, const HevcSubstream *,
                          HevcSource *rbsp, const HevcPicture *, const HevcDpb *,
                          const HevcSink *, const HevcSync *seed);
/* HEVC_END means this substream is complete. wpp_save is written only after
 * the second CTU of a tile row. Use hevc_job_save at a dependent boundary.
 */
HevcStatus hevc_job_ctu(HevcJob *, HevcSync *wpp_save);
void hevc_job_save(const HevcJob *, HevcSync *);

#endif
