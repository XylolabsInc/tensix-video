// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef H264_H
#define H264_H

#include <stddef.h>
#include <stdint.h>

#define H264_REFS 16
#define H264_LIST_REFS 32
#define H264_MAX_MBS 139264
#define H264_COEFFICIENTS 408
#define H264_PCM_SAMPLES 384
#define H264_RBSP_WIN_BYTES 65536u

typedef enum {
    H264_OK, H264_END, H264_INVALID, H264_SPACE, H264_MISSING,
    H264_PROFILE, H264_INTERLACE, H264_FMO, H264_ASO, H264_REDUNDANT,
    H264_UNSUPPORTED, H264_CHROMA, H264_BIT_DEPTH, H264_AUXILIARY
} H264Status;

typedef struct {
    const uint8_t *ebsp;
    uint32_t size;
    uint8_t type, ref_idc;
} H264Nal;

typedef uint8_t (*H264ByteFn)(void *, uint32_t);

typedef struct {
    const uint8_t *data;
    uint32_t size, pos;
    H264Status error;
    H264ByteFn fetch;
    void *ctx;
    uint32_t win_base, win_end;
    uint32_t bit_buf;
    uint32_t byte_pos;
    uint8_t bits_left;
    uint8_t pad[3];
} H264Bits;

/* Scaling weights and residual levels both use the frame scan order. */
typedef struct {
    uint8_t scale4[6][16], scale8[2][64];
} H264Scaling;

typedef struct {
    H264Scaling scaling;
    int32_t offset_nonref, offset_top_bottom, offset[255];
    int64_t cycle_delta;
    uint16_t width_mbs, height_mbs, crop[4];
    uint8_t valid, id, profile, level, constraints, refs, frame_num_bits;
    uint8_t poc_type, poc_lsb_bits, delta_always_zero, cycle, gaps, direct8;
    uint8_t bypass, scaling_present;
    uint8_t restriction, max_reorder, max_buffering;
} H264Sps;

typedef struct {
    H264Scaling scaling;
    int8_t initial_qp, chroma_qp[2];
    uint8_t valid, sps_id, cabac, bottom_poc, refs[2], weighted_p, weighted_b;
    uint8_t deblock, constrained_intra, redundant, transform8, scaling_present;
} H264Pps;

typedef struct {
    H264Sps sps[32];
    H264Pps pps[256];
} H264Params;

enum { H264_P = 0, H264_B = 1, H264_I = 2 };

typedef struct {
    uint8_t op;
    uint32_t a, b;
} H264Command;

typedef struct {
    int16_t weight[3], offset[3];
} H264Weight;

typedef struct {
    const H264Sps *sps;
    const H264Pps *pps;
    uint32_t first_mb, pps_id, frame_num, idr_id, poc_lsb;
    int32_t delta_poc[2];
    H264Command modify[2][H264_LIST_REFS], mmco[H264_LIST_REFS];
    H264Weight weight[2][H264_LIST_REFS];
    uint8_t weight_denom[2], mods[2], mmcos, adaptive, no_output_prior, long_term;
    uint8_t type, idr, ref_idc, spatial_direct, refs[2], cabac_init, qp, deblock;
    int8_t alpha_offset, beta_offset;
} H264Slice;

typedef enum {
    H264_I4, H264_I8, H264_I16, H264_PCM, H264_INTER16,
    H264_INTER16x8, H264_INTER8x16, H264_INTER8, H264_P_SKIP,
    H264_B_DIRECT, H264_B_SKIP
} H264MbKind;

typedef struct {
    int16_t x, y;
} H264Mv;

/* Array indices for modes and vectors are raster-order 4x4 blocks.
 * Reference picture IDs are replicated per 8x8 block. */
typedef struct {
    H264Mv mv[2][16];
    int32_t ref_id[2][4];
    int8_t ref[2][16];
    uint8_t mvd[2][16][2];
    int8_t intra_mode[16], intra16, chroma_mode;
    uint8_t nz[24], dc_mask, cbp, direct_mask, qp, transform8, kind;
} H264Mb;

typedef struct {
    /* Y [0,256), Cb [256,320), Cr [320,384), then Y/Cb/Cr DC.
     * AC uses 4x4 or 8x8 block scan order and coefficient scan order.
     * I16 luma and chroma reserve coefficient zero of each AC block. */
    int16_t level[H264_COEFFICIENTS];
    uint8_t pcm[H264_PCM_SAMPLES];
    uint8_t mb_type, sub_mb_type[4];
} H264Residual;

typedef struct {
    H264Mb *mb;
    H264Mb *mb_rows[2];
    uint32_t capacity;
    int32_t id, poc, top_poc, bottom_poc;
    int32_t frame_num_offset, poc_msb;
    uint16_t width, height;
    uint32_t frame_num;
    uint8_t non_existing, mb_window_rows;
} H264Picture;

H264Mb *h264_pic_mb(const H264Picture *p, uint32_t addr);

typedef struct {
    H264Picture pic;
    int32_t long_index; /* -1 for short-term */
} H264Reference;

typedef struct {
    H264Reference ref[H264_REFS];
    int32_t max_long_index, prev_poc_msb, prev_poc_lsb, prev_frame_offset;
    uint32_t prev_frame_num, prev_ref_frame_num;
    uint8_t count, have_previous;
} H264Dpb;

typedef struct {
    /* Each entry refers to an immutable DPB snapshot for the job's lifetime. */
    const H264Reference *ref[2][H264_LIST_REFS];
} H264Lists;

typedef struct {
    H264Bits bits;
    uint32_t bins, range, offset;
    uint8_t context[460];
} H264Cabac;

typedef struct {
    H264Cabac cabac;
    H264Residual residual;
    uint8_t qp, prev_delta_nonzero;
} H264SliceState;

typedef struct {
    uint32_t macroblocks, coded_bits, bins;
} H264SliceStats;

typedef void (*H264Emit)(void *, uint32_t, const H264Mb *, const H264Residual *);

void h264_params_init(H264Params *);
const char *h264_status(H264Status);
H264Status h264_next_nal(const uint8_t *, uint32_t, uint32_t *, H264Nal *);
H264Status h264_rbsp(const H264Nal *, uint8_t *, uint32_t, uint32_t *);
H264Status h264_sps(H264Params *, const uint8_t *, uint32_t);
H264Status h264_pps(H264Params *, const uint8_t *, uint32_t);
const H264Scaling *h264_scaling(const H264Slice *);
H264Bits h264_bits_stream(const uint8_t *, H264ByteFn, void *, uint32_t, uint32_t, uint32_t);
uint8_t h264_read_byte_aligned(H264Bits *);
void h264_read_bytes_aligned(H264Bits *, uint8_t *, unsigned);
H264Status h264_slice_header_bits(const H264Params *, const H264Nal *, H264Bits,
                                  H264Slice *, H264Bits *);
H264Status h264_slice_header(const H264Params *, const H264Nal *, const uint8_t *,
                             uint32_t, H264Slice *, H264Bits *);
int h264_same_picture(const H264Slice *, const H264Slice *);
H264Status h264_slice_order(uint32_t expected, const H264Slice *);

void h264_dpb_init(H264Dpb *);
H264Status h264_dpb_gaps(H264Dpb *, const H264Slice *);
H264Status h264_picture_prepare(const H264Dpb *, const H264Slice *,
                                H264Picture *, int32_t, H264Mb *, uint32_t);
H264Status h264_slice_lists(const H264Dpb *, const H264Picture *,
                            const H264Slice *, H264Lists *);
H264Status h264_picture_commit(H264Dpb *, const H264Slice *, const H264Picture *);
H264Status h264_decode_slice(const H264Slice *, H264Bits, const H264Picture *,
                             uint32_t limit, const H264Lists *, H264SliceState *, H264Emit,
                             void *, H264SliceStats *);

#endif
