// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

static unsigned current_ref_count(const HevcSlice *s)
{
    unsigned n = 0;
    for (unsigned i = 0; i < s->rps.count; ++i)
        n += s->rps.used[i];
    for (unsigned i = 0; i < s->lt_count; ++i)
        n += s->lt[i].used;
    return n;
}

static void references(HevcBits *b, HevcSlice *s)
{
    const HevcSps *seq = s->sps;
    s->poc_lsb = hevc_bits(b, seq->poc_bits);
    if (hevc_flag(b)) {
        unsigned i = hevc_bits(b, hevc_log2_ceil(seq->rps_count));
        if (i >= seq->rps_count)
            b->error = HEVC_INVALID;
        else
            hevc_copy(&s->rps, &seq->rps[i], sizeof(s->rps));
    } else {
        hevc_short_rps(b, seq, seq->rps_count, &s->rps);
    }
    if (seq->lt_present) {
        unsigned limit = HEVC_REFS - s->rps.count;
        unsigned from_sps = seq->lt_count ? hevc_ue_max(b, seq->lt_count) : 0;
        if (from_sps > limit) {
            b->error = HEVC_INVALID;
            return;
        }
        s->lt_count = from_sps + hevc_ue_max(b, limit - from_sps);
        uint32_t cycle = 0;
        for (unsigned i = 0; i < s->lt_count; ++i) {
            HevcLongRef *r = &s->lt[i];
            if (i < from_sps) {
                unsigned j = hevc_bits(b, hevc_log2_ceil(seq->lt_count));
                if (j >= seq->lt_count) {
                    b->error = HEVC_INVALID;
                    return;
                }
                r->lsb = seq->lt_lsb[j];
                r->used = seq->lt_used[j];
            } else {
                r->lsb = hevc_bits(b, seq->poc_bits);
                r->used = hevc_flag(b);
            }
            r->msb_present = hevc_flag(b);
            if (i == 0 || i == from_sps)
                cycle = 0;
            if (r->msb_present) {
                uint32_t delta = hevc_ue_max(b, (UINT32_MAX >> seq->poc_bits) - cycle);
                cycle += delta;
            }
            r->cycle = cycle;
        }
    }
    s->tmvp = seq->tmvp && hevc_flag(b);
}

static void weights(HevcBits *b, HevcSlice *s)
{
    s->denom[0] = hevc_ue_max(b, 7);
    s->denom[1] = s->denom[0] + hevc_se_range(b, -s->denom[0], 7 - s->denom[0]);
    for (unsigned list = 0; list < 2; ++list) {
        uint8_t y[HEVC_REFS], c[HEVC_REFS];
        for (unsigned i = 0; i < s->refs[list]; ++i)
            y[i] = hevc_flag(b);
        for (unsigned i = 0; i < s->refs[list]; ++i)
            c[i] = hevc_flag(b);
        for (unsigned i = 0; i < s->refs[list]; ++i) {
            HevcWeight *w = &s->weight[list][i];
            w->weight[0] = 1 << s->denom[0];
            if (y[i]) {
                w->weight[0] += hevc_se_range(b, -128, 127);
                w->offset[0] = hevc_se_range(b, -128, 127);
            }
            for (unsigned j = 1; j < 3; ++j) {
                w->weight[j] = 1 << s->denom[1];
                if (c[i]) {
                    w->weight[j] += hevc_se_range(b, -128, 127);
                    int delta = hevc_se_range(b, -512, 511);
                    w->offset[j] = hevc_clip(delta + 128 -
                                             ((128 * w->weight[j]) >> s->denom[1]), -128, 127);
                }
            }
        }
    }
}

static void inter_header(HevcBits *b, HevcSlice *s)
{
    const HevcPps *p = s->pps;
    s->refs[0] = p->refs[0];
    s->refs[1] = s->type == HEVC_B ? p->refs[1] : 0;
    if (hevc_flag(b)) {
        s->refs[0] = hevc_ue_max(b, 14) + 1;
        if (s->type == HEVC_B)
            s->refs[1] = hevc_ue_max(b, 14) + 1;
    }
    unsigned total = current_ref_count(s);
    if (total == 0) {
        b->error = HEVC_INVALID;
        return;
    }
    if (p->list_modify && total > 1)
        for (unsigned l = 0; l < 2; ++l) {
            if (!s->refs[l])
                break;
            s->list_modified[l] = hevc_flag(b);
            if (s->list_modified[l])
                for (unsigned i = 0; i < s->refs[l]; ++i) {
                    unsigned idx = hevc_bits(b, hevc_log2_ceil(total));
                    if (idx >= total)
                        b->error = HEVC_INVALID;
                    s->list_entry[l][i] = idx;
                }
        }
    s->mvd_l1_zero = s->type == HEVC_B && hevc_flag(b);
    s->cabac_init = p->cabac_init && hevc_flag(b);
    if (s->tmvp) {
        s->col_list = s->type == HEVC_B && !hevc_flag(b);
        if (s->refs[s->col_list] > 1)
            s->col_index = hevc_ue_max(b, s->refs[s->col_list] - 1);
    }
    if ((s->type == HEVC_P && p->weighted_p) || (s->type == HEVC_B && p->weighted_b))
        weights(b, s);
    else
        for (unsigned l = 0; l < 2; ++l)
            for (unsigned i = 0; i < s->refs[l]; ++i)
                for (unsigned c = 0; c < 3; ++c)
                    s->weight[l][i].weight[c] = 1;
    s->max_merge = 5 - hevc_ue_max(b, 4);
}

static void independent_header(HevcBits *b, HevcSlice *s)
{
    const HevcPps *p = s->pps;
    hevc_bits(b, p->extras);
    s->type = hevc_ue_max(b, HEVC_I);
    s->output = !p->output || hevc_flag(b);
    if (!hevc_idr(s->nal_type))
        references(b, s);
    if (s->sps->sao) {
        s->sao[0] = hevc_flag(b);
        s->sao[1] = hevc_flag(b);
    }
    if (s->type != HEVC_I)
        inter_header(b, s);
    s->qp = p->qp + hevc_se_range(b, -p->qp, 51 - p->qp);
    if (p->chroma_offsets)
        for (unsigned i = 0; i < 2; ++i) {
            s->chroma_qp[i] = hevc_se_range(b, -12, 12);
            int combined = s->chroma_qp[i] + p->chroma_qp[i];
            if (combined < -12 || combined > 12)
                b->error = HEVC_INVALID;
        }
    s->deblock_off = p->deblock_off;
    s->beta = p->beta;
    s->tc = p->tc;
    if (p->deblock_override && hevc_flag(b)) {
        s->deblock_off = hevc_flag(b);
        if (!s->deblock_off) {
            s->beta = hevc_se_range(b, -6, 6);
            s->tc = hevc_se_range(b, -6, 6);
        }
    }
    s->filter_slices = p->filter_slices;
    if (p->filter_slices && (s->sao[0] || s->sao[1] || !s->deblock_off))
        s->filter_slices = hevc_flag(b);
}

static HevcStatus tile_axis(uint32_t *boundary, const uint32_t *explicit_size,
                            uint32_t length, unsigned count, unsigned uniform)
{
    if (count > length)
        return HEVC_INVALID;
    for (unsigned i = 1; i < count; ++i) {
        boundary[i] = uniform ? i * length / count : boundary[i - 1] + explicit_size[i - 1];
        if (boundary[i] >= length)
            return HEVC_INVALID;
    }
    boundary[count] = length;
    return HEVC_OK;
}

HevcStatus hevc_slice_header(const HevcParams *params, const HevcNal *nal,
                            HevcSource *rbsp, uint32_t size, const HevcSlice *previous,
                            HevcSlice *s)
{
    if (size > UINT32_MAX / 8)
        return HEVC_SPACE;
    if (nal->type > 21 || (nal->type >= 10 && nal->type < 16))
        return HEVC_INVALID;
    HevcBits b = {rbsp, 0, size, 0, HEVC_OK};
    unsigned first = hevc_flag(&b);
    unsigned no_output = nal->type >= 16 && hevc_flag(&b);
    unsigned id = hevc_ue_max(&b, 63);
    if (b.error)
        return b.error;
    const HevcPps *p = &params->pps[id];
    if (!p->valid)
        return HEVC_MISSING;
    const HevcSps *seq = &params->sps[p->sps_id];
    if (!seq->valid)
        return HEVC_MISSING;
    uint32_t count = seq->cols * seq->rows;
    unsigned dependent = 0;
    uint32_t address = 0;
    if (!first) {
        dependent = p->dependent && hevc_flag(&b);
        address = hevc_bits(&b, hevc_log2_ceil(count));
        if (!address || address >= count)
            return HEVC_INVALID;
    }
    if (dependent) {
        if (!previous || previous->pps != p || previous->sps != seq ||
            previous->nal_type != nal->type || previous->temporal_id != nal->temporal_id ||
            hevc_rs_to_ts(previous, previous->address) >= hevc_rs_to_ts(previous, address))
            return HEVC_ORDER;
        if (s != previous)
            hevc_copy(s, previous, sizeof(*s));
    } else {
        hevc_clear(s, sizeof(*s));
        s->sps = seq;
        s->pps = p;
        s->nal_type = nal->type;
        s->temporal_id = nal->temporal_id;
        s->independent_address = address;
        if (p->qp_depth > seq->ctb - seq->min_cb || p->merge_level > seq->ctb ||
            tile_axis(s->col, p->col_width, seq->cols, p->cols, p->uniform) ||
            tile_axis(s->row, p->row_height, seq->rows, p->rows, p->uniform))
            return HEVC_INVALID;
        independent_header(&b, s);
    }
    s->first = first;
    s->no_output_prior = no_output;
    s->dependent = dependent;
    s->address = address;
    s->entry_count = 0;
    s->offset_bits = 0;
    if (p->tiles || p->wpp) {
        s->entry_count = hevc_ue_max(&b, count - 1);
        if (s->entry_count) {
            s->offset_bits = hevc_ue_max(&b, 31) + 1;
            s->entry_bit = b.pos;
            for (uint32_t i = 0; i < s->entry_count && !b.error; ++i)
                hevc_bits(&b, s->offset_bits);
        }
    }
    if (p->header_extension) {
        uint32_t n = hevc_ue_max(&b, size);
        for (uint32_t i = 0; i < n && !b.error; ++i)
            hevc_bits(&b, 8);
    }
    hevc_align(&b);
    s->data_byte = b.pos >> 3;
    if (s->data_byte >= size)
        return HEVC_INVALID;
    return b.error;
}

HevcStatus hevc_poc(HevcPoc *state, HevcSlice *s)
{
    if (!s->first || s->dependent)
        return HEVC_ORDER;
    int32_t period = 1 << s->sps->poc_bits;
    int32_t lsb = s->poc_lsb;
    int64_t msb = 0;
    unsigned type = s->nal_type;
    if (type >= 16)
        state->no_rasl_output = type <= 20 || !state->have_prev || state->after_eos;
    s->no_rasl_output = state->no_rasl_output;
    if (type >= 16 && s->no_rasl_output) {
        msb = 0;
    } else if (state->have_prev) {
        int32_t prev_lsb = (uint32_t)state->prev_tid0 & (period - 1);
        msb = (int64_t)state->prev_tid0 - prev_lsb;
        if (lsb < prev_lsb && prev_lsb - lsb >= period / 2)
            msb += period;
        else if (lsb > prev_lsb && lsb - prev_lsb > period / 2)
            msb -= period;
    }
    if (msb + lsb < INT32_MIN || msb + lsb > INT32_MAX)
        return HEVC_INVALID;
    s->poc = msb + lsb;
    if (s->temporal_id == 0 && (type >= 16 || (type < 6 && (type & 1)))) {
        state->prev_tid0 = s->poc;
        state->have_prev = 1;
    }
    state->after_eos = 0;
    return HEVC_OK;
}

const HevcRefPic *hevc_reference(const HevcDpb *dpb, int32_t poc)
{
    for (unsigned i = 0; i < dpb->count; ++i)
        if (dpb->picture[i].poc == poc)
            return &dpb->picture[i];
    return NULL;
}

HevcStatus hevc_lists(const HevcDpb *dpb, HevcSlice *s)
{
    HevcReference ref[HEVC_REFS];
    uint8_t used[HEVC_REFS];
    unsigned n = s->rps.count;
    if (dpb->count > HEVC_REFS || n + s->lt_count > HEVC_REFS)
        return HEVC_INVALID;
    for (unsigned i = 0; i < n; ++i) {
        int64_t poc = (int64_t)s->poc + s->rps.delta[i];
        if (poc < INT32_MIN || poc > INT32_MAX)
            return HEVC_INVALID;
        ref[i].poc = poc;
        ref[i].long_term = 0;
        used[i] = s->rps.used[i];
    }
    unsigned period = 1u << s->sps->poc_bits;
    for (unsigned i = 0; i < s->lt_count; ++i, ++n) {
        const HevcLongRef *r = &s->lt[i];
        int64_t poc = (int64_t)s->poc - s->poc_lsb + r->lsb;
        if (r->msb_present) {
            poc -= (uint32_t)(r->cycle << s->sps->poc_bits);
        } else {
            unsigned matches = 0;
            for (unsigned j = 0; j < dpb->count; ++j) {
                int32_t candidate = dpb->picture[j].poc;
                if (((uint32_t)candidate & (period - 1)) == r->lsb) {
                    ++matches;
                    poc = candidate;
                }
            }
            if (matches > 1)
                return HEVC_REFERENCE;
            if (matches == 0 && r->used)
                return HEVC_REFERENCE;
        }
        if (poc < INT32_MIN || poc > INT32_MAX)
            return HEVC_INVALID;
        ref[n].poc = poc;
        ref[n].long_term = 1;
        used[n] = r->used;
    }
    s->keep_count = n;
    for (unsigned i = 0; i < n; ++i) {
        if (used[i] && !hevc_reference(dpb, ref[i].poc))
            return HEVC_REFERENCE;
        s->keep[i] = ref[i];
    }
    for (unsigned l = 0; l < 2; ++l) {
        if (!s->refs[l])
            break;
        unsigned begin[3] = {0, s->rps.negative, s->rps.count};
        unsigned end[3] = {s->rps.negative, s->rps.count, n};
        HevcReference order[HEVC_REFS];
        unsigned count = 0;
        for (unsigned j = 0; j < 3; ++j) {
            unsigned k = j < 2 ? j ^ l : 2;
            for (unsigned i = begin[k]; i < end[k]; ++i)
                if (used[i])
                    order[count++] = ref[i];
        }
        if (!count)
            return HEVC_REFERENCE;
        for (unsigned i = 0; i < s->refs[l]; ++i)
            s->list[l][i] = order[s->list_modified[l] ? s->list_entry[l][i] : i % count];
    }
    return HEVC_OK;
}
