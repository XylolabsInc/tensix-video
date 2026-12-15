// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

/* Table A.8 and the picture dimension constraint in Annex A. */
#define MAX_LUMA_SAMPLES 142606336u
#define MAX_LUMA_DIMENSION 33776u
#define MAX_CTU_AXIS ((MAX_LUMA_DIMENSION + 15) / 16)

static void read_profile(HevcBits *b, HevcPtl *p)
{
    p->profile_space = hevc_bits(b, 2);
    p->tier = hevc_flag(b);
    p->profile = hevc_bits(b, 5);
    p->compatibility = hevc_bits(b, 32);
    /* The general and sublayer constraint fields each occupy 48 bits. */
    p->constraints_hi = hevc_bits(b, 32);
    p->constraints_lo = hevc_bits(b, 16);
    if (!b->error && (p->profile_space ||
        (p->profile != 1 && (p->profile != 0 || !(p->compatibility & (1u << 30))))))
        b->error = HEVC_PROFILE;
}

static void read_ptl(HevcBits *b, unsigned layers, HevcPtl *ptl)
{
    uint8_t flags[6];
    read_profile(b, &ptl[0]);
    ptl[0].level = hevc_bits(b, 8);
    for (unsigned i = 0; i + 1 < layers; ++i)
        flags[i] = hevc_bits(b, 2);
    if (layers > 1)
        hevc_bits(b, 2 * (9 - layers));
    for (unsigned i = 0; i + 1 < layers; ++i) {
        if (flags[i] & 2)
            read_profile(b, &ptl[i + 1]);
        if (flags[i] & 1)
            ptl[i + 1].level = hevc_bits(b, 8);
    }
}

typedef struct {
    unsigned nal, vcl, sub_pic;
} Hrd;

static void skip_hrd(HevcBits *b, unsigned common, unsigned layers, Hrd *h)
{
    if (common) {
        h->nal = hevc_flag(b);
        h->vcl = hevc_flag(b);
        if (h->nal || h->vcl) {
            h->sub_pic = hevc_flag(b);
            if (h->sub_pic)
                hevc_bits(b, 19);
            hevc_bits(b, h->sub_pic ? 27 : 23);
        }
    }
    for (unsigned i = 0; i < layers; ++i) {
        unsigned fixed = hevc_flag(b), low_delay = 0;
        if (!fixed)
            fixed = hevc_flag(b);
        if (fixed)
            hevc_ue(b);
        else
            low_delay = hevc_flag(b);
        unsigned count = low_delay ? 1 : hevc_ue_max(b, 31) + 1;
        for (unsigned j = 0; j < h->nal + h->vcl; ++j) {
            for (unsigned k = 0; k < count; ++k) {
                hevc_ue(b);
                hevc_ue(b);
                if (h->sub_pic) {
                    hevc_ue(b);
                    hevc_ue(b);
                }
                hevc_flag(b);
            }
        }
    }
}

static void skip_vui(HevcBits *b, unsigned layers)
{
    if (hevc_flag(b) && hevc_bits(b, 8) == 255)
        hevc_bits(b, 32);
    if (hevc_flag(b))
        hevc_flag(b);
    if (hevc_flag(b)) {
        hevc_bits(b, 4);
        if (hevc_flag(b))
            hevc_bits(b, 24);
    }
    if (hevc_flag(b)) {
        hevc_ue(b);
        hevc_ue(b);
    }
    hevc_bits(b, 3);
    if (hevc_flag(b))
        for (unsigned i = 0; i < 4; ++i)
            hevc_ue(b);
    if (hevc_flag(b)) {
        hevc_bits(b, 32);
        hevc_bits(b, 32);
        if (hevc_flag(b))
            hevc_ue(b);
        if (hevc_flag(b)) {
            Hrd h = {0, 0, 0};
            skip_hrd(b, 1, layers, &h);
        }
    }
    if (hevc_flag(b)) {
        hevc_bits(b, 3);
        for (unsigned i = 0; i < 5; ++i)
            hevc_ue(b);
    }
}

static void ordering(HevcBits *b, unsigned layers, uint32_t *buffering,
                     uint32_t *reorder, uint32_t *latency)
{
    unsigned start = hevc_flag(b) ? 0 : layers - 1;
    for (unsigned i = start; i < layers; ++i) {
        buffering[i] = 1 + hevc_ue_max(b, HEVC_REFS - 1);
        reorder[i] = hevc_ue_max(b, buffering[i] - 1);
        latency[i] = hevc_ue(b);
    }
    for (unsigned i = 0; i < start; ++i) {
        buffering[i] = buffering[start];
        reorder[i] = reorder[start];
        latency[i] = latency[start];
    }
}

static void skip_extension_data(HevcBits *b)
{
    if (b->error)
        return;
    if (!b->size) {
        b->error = HEVC_INVALID;
        return;
    }
    unsigned last = hevc_src_byte(b->src, b->base + b->size - 1);
    if (!last) {
        b->error = HEVC_INVALID;
        return;
    }
    uint32_t stop = 8 * b->size - 1;
    while (!(last & 1)) {
        last >>= 1;
        --stop;
    }
    if (stop < b->pos)
        b->error = HEVC_INVALID;
    else
        b->pos = stop;
}

static HevcStatus read_vps(HevcBits *b, HevcVps *v)
{
    hevc_clear(v, sizeof(*v));
    hevc_bits(b, 2);
    if (hevc_bits(b, 6))
        return HEVC_MULTILAYER;
    v->sublayers = hevc_bits(b, 3) + 1;
    v->nesting = hevc_flag(b);
    if (v->sublayers > 7 || hevc_bits(b, 16) != 65535)
        return HEVC_INVALID;
    read_ptl(b, v->sublayers, v->ptl);
    ordering(b, v->sublayers, v->buffering, v->reorder, v->latency);
    if (hevc_bits(b, 6))
        return HEVC_MULTILAYER;
    unsigned layer_sets = hevc_ue_max(b, 1023) + 1;
    for (unsigned i = 1; i < layer_sets; ++i)
        hevc_flag(b);
    if (hevc_flag(b)) {
        hevc_bits(b, 32);
        hevc_bits(b, 32);
        if (hevc_flag(b))
            hevc_ue(b);
        unsigned count = hevc_ue_max(b, layer_sets);
        Hrd h = {0, 0, 0};
        for (unsigned i = 0; i < count; ++i) {
            hevc_ue_max(b, layer_sets - 1);
            skip_hrd(b, i == 0 || hevc_flag(b), v->sublayers, &h);
        }
    }
    if (hevc_flag(b))
        skip_extension_data(b);
    hevc_tail(b);
    v->valid = b->error == HEVC_OK;
    return b->error;
}

/* H.265 Tables 7-5 and 7-6. */
static const uint8_t default_8[2][64] = {
    {
        16,16,16,16,16,16,16,16,16,16,17,16,17,16,17,18,
        17,18,18,17,18,21,19,20,21,20,19,21,24,22,22,24,
        24,22,22,24,25,25,27,30,27,25,25,29,31,35,35,31,
        29,36,41,44,41,36,47,54,54,47,65,70,65,88,88,115
    }, {
        16,16,16,16,16,16,16,16,16,16,17,17,17,17,17,18,
        18,18,18,18,18,20,20,20,20,20,20,20,24,24,24,24,
        24,24,24,24,25,25,25,25,25,25,25,28,28,28,28,28,
        28,33,33,33,33,33,41,41,41,41,54,54,54,71,71,91
    }
};

static void scaling_list(HevcBits *b, HevcScaling *s, unsigned present)
{
    for (unsigned size = 0; size < 4; ++size) {
        unsigned step = size == 3 ? 3 : 1;
        unsigned side = size == 0 ? 4 : 8;
        for (unsigned m = 0; m < 6; m += step) {
            unsigned explicit = present && hevc_flag(b);
            unsigned delta = present && !explicit ? hevc_ue_max(b, m / step) : 0;
            unsigned ref = m - delta * step;
            if (delta != 0) {
                hevc_copy(s->coeff[size][m], s->coeff[size][ref], side * side);
                if (size > 1)
                    s->dc[size - 2][m] = s->dc[size - 2][ref];
                continue;
            }
            int next = 8;
            if (size > 1) {
                if (explicit)
                    next = 8 + hevc_se_range(b, -7, 247);
                s->dc[size - 2][m] = explicit ? next : 16;
            }
            for (unsigned i = 0; i < side * side; ++i) {
                unsigned v = size == 0 ? 16 : default_8[m >= 3][i];
                if (explicit) {
                    next = (next + hevc_se_range(b, -128, 127) + 256) & 255;
                    if (next == 0)
                        b->error = HEVC_INVALID;
                    v = next;
                }
                s->coeff[size][m][hevc_diagonal(side, i)] = v;
            }
        }
    }
}

static void add_delta(HevcBits *b, HevcRps *r, int32_t delta, unsigned used)
{
    if (!delta || r->count == HEVC_REFS) {
        b->error = HEVC_INVALID;
        return;
    }
    /* Negative deltas nearest first, followed by ascending positive ones. */
    unsigned i = r->count++;
    while (i != 0) {
        int32_t prev = r->delta[i - 1];
        if (delta < 0 ? prev < 0 && prev >= delta : prev < 0 || prev <= delta)
            break;
        r->delta[i] = prev;
        r->used[i] = r->used[i - 1];
        --i;
    }
    r->delta[i] = delta;
    r->used[i] = used;
    r->negative += delta < 0;
}

HevcStatus hevc_short_rps(HevcBits *b, const HevcSps *s, unsigned index, HevcRps *r)
{
    hevc_clear(r, sizeof(*r));
    if (index && hevc_flag(b)) {
        unsigned back = index == s->rps_count ? hevc_ue_max(b, index - 1) + 1 : 1;
        const HevcRps *ref = &s->rps[index - back];
        unsigned sign = hevc_flag(b);
        int32_t delta = (int32_t)hevc_ue_max(b, 32767) + 1;
        if (sign)
            delta = -delta;
        for (unsigned i = 0; i <= ref->count; ++i) {
            unsigned used = hevc_flag(b);
            unsigned present = used || hevc_flag(b);
            int32_t d = delta + (i < ref->count ? ref->delta[i] : 0);
            if (present && d != 0)
                add_delta(b, r, d, used);
        }
    } else {
        unsigned neg = hevc_ue_max(b, HEVC_REFS);
        unsigned pos = hevc_ue_max(b, HEVC_REFS - neg);
        r->negative = neg;
        r->count = neg + pos;
        int32_t delta = 0;
        for (unsigned i = 0; i < r->count; ++i) {
            if (i == neg)
                delta = 0;
            int32_t step = (int32_t)hevc_ue_max(b, 32767) + 1;
            delta += i < neg ? -step : step;
            r->delta[i] = delta;
            r->used[i] = hevc_flag(b);
        }
    }
    return b->error;
}

static HevcStatus extensions(HevcBits *b)
{
    if (hevc_flag(b)) {
        unsigned flags = hevc_bits(b, 8);
        if (flags & 64)
            return HEVC_MULTILAYER;
        if (flags & 0xf0)
            return HEVC_EXTENSION;
        if (flags & 15)
            skip_extension_data(b);
    }
    hevc_tail(b);
    return b->error;
}

static HevcStatus read_sps(HevcBits *b, HevcSps *s, unsigned vps, unsigned layers,
                           unsigned nesting, const HevcPtl *ptl)
{
    hevc_clear(s, sizeof(*s));
    s->vps_id = vps;
    s->sublayers = layers;
    s->nesting = nesting;
    hevc_copy(s->ptl, ptl, sizeof(s->ptl));
    unsigned chroma = hevc_ue(b);
    if (!b->error && chroma != 1)
        return HEVC_CHROMA;
    s->width = hevc_ue_max(b, MAX_LUMA_DIMENSION);
    s->height = hevc_ue_max(b, MAX_LUMA_DIMENSION);
    if (s->width == 0 || s->height == 0 || s->width * s->height > MAX_LUMA_SAMPLES)
        return HEVC_INVALID;
    if (hevc_flag(b)) {
        for (unsigned i = 0; i < 4; ++i)
            s->crop[i] = 2 * hevc_ue_max(b, (i < 2 ? s->width : s->height) / 2);
        if (s->crop[0] + s->crop[1] >= s->width || s->crop[2] + s->crop[3] >= s->height)
            return HEVC_INVALID;
    }
    unsigned bit_depth_y = hevc_ue(b), bit_depth_c = hevc_ue(b);
    if (!b->error && (bit_depth_y || bit_depth_c))
        return HEVC_BIT_DEPTH;
    s->poc_bits = hevc_ue_max(b, 12) + 4;
    ordering(b, layers, s->buffering, s->reorder, s->latency);
    s->min_cb = hevc_ue_max(b, 3) + 3;
    s->ctb = s->min_cb + hevc_ue_max(b, 6 - s->min_cb);
    s->min_tb = hevc_ue_max(b, s->min_cb - 3) + 2;
    unsigned max_tb = s->ctb < 5 ? s->ctb : 5;
    s->max_tb = s->min_tb + hevc_ue_max(b, max_tb - s->min_tb);
    s->inter_depth = hevc_ue_max(b, s->ctb - s->min_tb);
    s->intra_depth = hevc_ue_max(b, s->ctb - s->min_tb);
    if (s->ctb < 4 || ((s->width | s->height) & ((1u << s->min_cb) - 1)))
        return HEVC_INVALID;
    s->cols = (s->width + (1u << s->ctb) - 1) >> s->ctb;
    s->rows = (s->height + (1u << s->ctb) - 1) >> s->ctb;
    s->scaling_enabled = hevc_flag(b);
    if (s->scaling_enabled) {
        s->scaling_present = hevc_flag(b);
        scaling_list(b, &s->scaling, s->scaling_present);
    }
    s->amp = hevc_flag(b);
    s->sao = hevc_flag(b);
    s->pcm = hevc_flag(b);
    if (s->pcm) {
        s->pcm_depth[0] = hevc_bits(b, 4) + 1;
        s->pcm_depth[1] = hevc_bits(b, 4) + 1;
        s->min_pcm = hevc_ue_max(b, max_tb - 3) + 3;
        s->max_pcm = s->min_pcm + hevc_ue_max(b, max_tb - s->min_pcm);
        s->pcm_no_filter = hevc_flag(b);
        if (s->pcm_depth[0] > 8 || s->pcm_depth[1] > 8)
            return HEVC_INVALID;
    }
    s->rps_count = hevc_ue_max(b, HEVC_RPS_SETS);
    for (unsigned i = 0; i < s->rps_count && !b->error; ++i)
        hevc_short_rps(b, s, i, &s->rps[i]);
    s->lt_present = hevc_flag(b);
    if (s->lt_present) {
        s->lt_count = hevc_ue_max(b, HEVC_LT_SPS);
        for (unsigned i = 0; i < s->lt_count; ++i) {
            s->lt_lsb[i] = hevc_bits(b, s->poc_bits);
            s->lt_used[i] = hevc_flag(b);
        }
    }
    s->tmvp = hevc_flag(b);
    s->smooth = hevc_flag(b);
    if (hevc_flag(b))
        skip_vui(b, s->sublayers);
    HevcStatus status = extensions(b);
    s->valid = status == HEVC_OK;
    return status;
}

static HevcStatus read_pps(HevcBits *b, HevcPps *p)
{
    hevc_clear(p, sizeof(*p));
    p->sps_id = hevc_ue_max(b, 15);
    p->dependent = hevc_flag(b);
    p->output = hevc_flag(b);
    p->extras = hevc_bits(b, 3);
    p->sign_hide = hevc_flag(b);
    p->cabac_init = hevc_flag(b);
    p->refs[0] = hevc_ue_max(b, 14) + 1;
    p->refs[1] = hevc_ue_max(b, 14) + 1;
    p->qp = 26 + hevc_se_range(b, -26, 25);
    p->constrained_intra = hevc_flag(b);
    p->transform_skip = hevc_flag(b);
    p->qp_delta = hevc_flag(b);
    if (p->qp_delta)
        p->qp_depth = hevc_ue_max(b, 3);
    p->chroma_qp[0] = hevc_se_range(b, -12, 12);
    p->chroma_qp[1] = hevc_se_range(b, -12, 12);
    p->chroma_offsets = hevc_flag(b);
    p->weighted_p = hevc_flag(b);
    p->weighted_b = hevc_flag(b);
    p->bypass = hevc_flag(b);
    p->tiles = hevc_flag(b);
    p->wpp = hevc_flag(b);
    p->cols = p->rows = 1;
    p->filter_tiles = 1;
    if (p->tiles) {
        p->cols = hevc_ue_max(b, HEVC_TILE_LIMIT - 1) + 1;
        p->rows = hevc_ue_max(b, HEVC_TILE_LIMIT - 1) + 1;
        p->uniform = hevc_flag(b);
        if (!p->uniform) {
            for (unsigned i = 0; i + 1 < p->cols; ++i)
                p->col_width[i] = hevc_ue_max(b, MAX_CTU_AXIS - 1) + 1;
            for (unsigned i = 0; i + 1 < p->rows; ++i)
                p->row_height[i] = hevc_ue_max(b, MAX_CTU_AXIS - 1) + 1;
        }
        p->filter_tiles = hevc_flag(b);
    }
    p->filter_slices = hevc_flag(b);
    if (hevc_flag(b)) {
        p->deblock_override = hevc_flag(b);
        p->deblock_off = hevc_flag(b);
        if (!p->deblock_off) {
            p->beta = hevc_se_range(b, -6, 6);
            p->tc = hevc_se_range(b, -6, 6);
        }
    }
    p->scaling_present = hevc_flag(b);
    if (p->scaling_present)
        scaling_list(b, &p->scaling, 1);
    p->list_modify = hevc_flag(b);
    p->merge_level = hevc_ue_max(b, 4) + 2;
    p->header_extension = hevc_flag(b);
    HevcStatus status = extensions(b);
    p->valid = status == HEVC_OK;
    return status;
}

HevcStatus hevc_parameter_set(HevcParams *params, unsigned type, HevcSource *rbsp,
                              uint32_t size)
{
    if (size > UINT32_MAX / 8)
        return HEVC_SPACE;
    HevcBits b = {rbsp, 0, size, 0, HEVC_OK};
    if (type == 32) {
        unsigned id = hevc_bits(&b, 4);
        return read_vps(&b, &params->vps[id]);
    }
    if (type == 33) {
        unsigned vps = hevc_bits(&b, 4);
        unsigned layers = hevc_bits(&b, 3) + 1;
        unsigned nesting = hevc_flag(&b);
        if (layers > 7)
            return HEVC_INVALID;
        HevcPtl ptl[7];
        hevc_clear(ptl, sizeof(ptl));
        read_ptl(&b, layers, ptl);
        unsigned id = hevc_ue_max(&b, 15);
        if (b.error)
            return b.error;
        return read_sps(&b, &params->sps[id], vps, layers, nesting, ptl);
    }
    if (type == 34) {
        unsigned id = hevc_ue_max(&b, 63);
        return b.error ? b.error : read_pps(&b, &params->pps[id]);
    }
    return HEVC_INVALID;
}
