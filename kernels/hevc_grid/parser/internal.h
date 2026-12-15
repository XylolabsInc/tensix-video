// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef HEVC_INTERNAL_H
#define HEVC_INTERNAL_H

#include "hevc.h"

void hevc_clear(void *out, size_t n);
void hevc_copy(void *out, const void *in, size_t n);
uint32_t hevc_bits(HevcBits *, unsigned n);
uint32_t hevc_ue(HevcBits *);
uint32_t hevc_ue_max(HevcBits *, uint32_t max);
int32_t hevc_se(HevcBits *);
int32_t hevc_se_range(HevcBits *, int32_t lo, int32_t hi);
unsigned hevc_log2_ceil(uint32_t n);
void hevc_align(HevcBits *);
void hevc_tail(HevcBits *);
unsigned hevc_diagonal(unsigned side, unsigned index);

static inline int hevc_clip(int x, int lo, int hi)
{
    return x < lo ? lo : x > hi ? hi : x;
}

static inline uint8_t hevc_src_byte(HevcSource *s, uint32_t offset)
{
    if (offset < s->win_start || offset >= s->win_end)
        s->fetch(s->ctx, offset, &s->buf, &s->win_start, &s->win_end);
    return s->buf[offset - s->win_start];
}

static inline unsigned hevc_flag(HevcBits *b)
{
    if (b->error)
        return 0;
    uint32_t pos = b->pos;
    if ((pos >> 3) >= b->size || pos == UINT32_MAX) {
        b->error = HEVC_INVALID;
        return 0;
    }
    b->pos = pos + 1;
    return (hevc_src_byte(b->src, b->base + (pos >> 3)) >> (7 - (pos & 7))) & 1;
}

static inline unsigned hevc_idr(unsigned type)
{
    return type == 19 || type == 20;
}

void hevc_tile_bounds(const HevcSlice *, uint32_t rs, uint32_t bounds[4]);
HevcStatus hevc_short_rps(HevcBits *, const HevcSps *, unsigned, HevcRps *);
const HevcRefPic *hevc_reference(const HevcDpb *, int32_t poc);

enum {
    H_SAO_MERGE = 0, H_SAO_TYPE = H_SAO_MERGE + 1,
    H_SPLIT = H_SAO_TYPE + 1, H_BYPASS = H_SPLIT + 3,
    H_SKIP = H_BYPASS + 1, H_PRED_MODE = H_SKIP + 3,
    H_PART = H_PRED_MODE + 1, H_INTRA_PREV = H_PART + 4,
    H_CHROMA_MODE = H_INTRA_PREV + 1, H_ROOT_CBF = H_CHROMA_MODE + 1,
    H_MERGE = H_ROOT_CBF + 1, H_MERGE_IDX = H_MERGE + 1,
    H_INTER_IDC = H_MERGE_IDX + 1, H_REF = H_INTER_IDC + 5,
    H_MVP = H_REF + 2, H_SPLIT_TU = H_MVP + 1,
    H_CBF_Y = H_SPLIT_TU + 3, H_CBF_C = H_CBF_Y + 2,
    H_MVD0 = H_CBF_C + 5, H_MVD1 = H_MVD0 + 1,
    H_QP = H_MVD1 + 1, H_TS = H_QP + 2,
    H_LAST_X = H_TS + 2, H_LAST_Y = H_LAST_X + 18,
    H_CODED_GROUP = H_LAST_Y + 18, H_SIG = H_CODED_GROUP + 4,
    H_GREATER1 = H_SIG + 42, H_GREATER2 = H_GREATER1 + 24,
    H_MODELS = H_GREATER2 + 6
};

void hevc_cabac_models(HevcCabac *, unsigned type, unsigned qp);
void hevc_cabac_restart(HevcCabac *);
unsigned hevc_cabac_decision(HevcCabac *, unsigned ctx);
unsigned hevc_cabac_bypass(HevcCabac *);
unsigned hevc_cabac_terminate(HevcCabac *);
uint32_t hevc_bypass_bits(HevcCabac *, unsigned n);
unsigned hevc_unary(HevcCabac *, unsigned max);
uint32_t hevc_eg(HevcCabac *, unsigned k, unsigned max_prefix);

HevcCell *hevc_cell(const HevcJob *, unsigned x, unsigned y);
const HevcCell *hevc_neighbor(const HevcJob *, int x, int y);
void hevc_motion(HevcJob *, HevcCu *, unsigned index, unsigned x, unsigned y,
                 unsigned w, unsigned h, unsigned depth);
void hevc_residual(HevcJob *, const HevcCu *, HevcTb *, unsigned intra_mode);

#endif
