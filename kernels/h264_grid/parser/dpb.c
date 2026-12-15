// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

void h264_dpb_init(H264Dpb *dpb)
{
    h264_zero(dpb, sizeof(*dpb));
    dpb->max_long_index = -1;
}

static int fits_i32(int64_t value)
{
    return value >= INT32_MIN && value <= INT32_MAX;
}

H264Status h264_picture_prepare(const H264Dpb *d, const H264Slice *s,
                                H264Picture *p, int32_t id, H264Mb *mb,
                                uint32_t capacity)
{
    const H264Sps *seq = s->sps;
    uint32_t max_frame = 1u << seq->frame_num_bits;
    int64_t top, bottom, msb = 0, frame_offset = s->idr ? 0 : d->prev_frame_offset;
    if (mb && capacity < (uint32_t)seq->width_mbs * seq->height_mbs)
        return H264_SPACE;
    if (!s->idr && s->frame_num < d->prev_frame_num)
        frame_offset += max_frame;
    if (!fits_i32(frame_offset))
        return H264_INVALID;
    if (seq->poc_type == 0) {
        int max_lsb = 1 << seq->poc_lsb_bits;
        int64_t lsb_delta = (int64_t)s->poc_lsb - (s->idr ? 0 : d->prev_poc_lsb);
        msb = s->idr ? 0 : d->prev_poc_msb;
        if (lsb_delta <= -max_lsb / 2)
            msb += max_lsb;
        else if (lsb_delta > max_lsb / 2)
            msb -= max_lsb;
        top = msb + s->poc_lsb;
        bottom = top + s->delta_poc[1];
    } else if (seq->poc_type == 1) {
        uint32_t frame = seq->cycle ? (uint32_t)frame_offset + s->frame_num : 0;
        top = 0;
        if (!s->ref_idc && frame)
            --frame;
        if (frame) {
            unsigned i, last = (frame - 1) % seq->cycle;
            top = (int64_t)((frame - 1) / seq->cycle) * seq->cycle_delta;
            for (i = 0; i <= last; ++i)
                top += seq->offset[i];
        }
        if (!s->ref_idc)
            top += seq->offset_nonref;
        top += s->delta_poc[0];
        bottom = top + seq->offset_top_bottom + (int64_t)s->delta_poc[1];
    } else {
        top = s->idr ? 0 : 2 * (frame_offset + s->frame_num) - !s->ref_idc;
        bottom = top;
    }
    if (!fits_i32(top) || !fits_i32(bottom) || !fits_i32(msb))
        return H264_INVALID;
    p->mb = mb;
    p->capacity = capacity;
    p->id = id;
    p->width = seq->width_mbs;
    p->height = seq->height_mbs;
    p->frame_num = s->frame_num;
    p->frame_num_offset = (int32_t)frame_offset;
    p->poc_msb = (int32_t)msb;
    p->top_poc = (int32_t)top;
    p->bottom_poc = (int32_t)bottom;
    p->poc = top < bottom ? (int32_t)top : (int32_t)bottom;
    p->non_existing = 0;
    return H264_OK;
}

static int pic_num(const H264Reference *r, uint32_t current, uint32_t max)
{
    return (int)r->pic.frame_num - (r->pic.frame_num > current ? (int)max : 0);
}

static int ref_index(const H264Dpb *d, uint32_t current, uint32_t max,
                     int is_long, int index)
{
    unsigned i;
    for (i = 0; i < d->count; ++i) {
        const H264Reference *r = &d->ref[i];
        if (is_long ? r->long_index == index :
            r->long_index < 0 && pic_num(r, current, max) == index)
            return (int)i;
    }
    return -1;
}

static void remove_ref(H264Dpb *d, unsigned i)
{
    d->ref[i] = d->ref[--d->count];
}

static unsigned reference_limit(const H264Slice *s)
{
    return s->sps->refs ? s->sps->refs : 1;
}

static H264Status sliding_window(H264Dpb *d, const H264Slice *s)
{
    uint32_t max = 1u << s->sps->frame_num_bits;
    while (d->count >= reference_limit(s)) {
        int oldest = -1, lowest = INT32_MAX;
        unsigned i;
        for (i = 0; i < d->count; ++i) {
            const H264Reference *r = &d->ref[i];
            int num = pic_num(r, s->frame_num, max);
            if (r->long_index < 0 && num < lowest) {
                oldest = (int)i;
                lowest = num;
            }
        }
        if (oldest < 0)
            return H264_INVALID;
        remove_ref(d, (unsigned)oldest);
    }
    return H264_OK;
}

static void add_ref(H264Dpb *d, const H264Picture *p, int long_index)
{
    d->ref[d->count].pic = *p;
    d->ref[d->count++].long_index = long_index;
}

H264Status h264_dpb_gaps(H264Dpb *d, const H264Slice *s)
{
    uint32_t mask = (1u << s->sps->frame_num_bits) - 1;
    uint32_t next = (d->prev_ref_frame_num + 1) & mask;
    H264Slice skipped;
    if (s->idr || !d->have_previous || s->frame_num == d->prev_ref_frame_num ||
        s->frame_num == next)
        return H264_OK;
    if (!s->sps->gaps)
        return H264_MISSING;
    h264_zero(&skipped, sizeof(skipped));
    skipped.sps = s->sps;
    skipped.ref_idc = 1;
    for (; next != s->frame_num; next = (next + 1) & mask) {
        H264Picture p;
        H264Status result;
        skipped.frame_num = next;
        result = h264_picture_prepare(d, &skipped, &p, -2 - (int32_t)next, 0, 0);
        if (result)
            return result;
        result = sliding_window(d, &skipped);
        if (result)
            return result;
        p.non_existing = 1;
        add_ref(d, &p, -1);
        d->prev_frame_num = next;
        d->prev_ref_frame_num = next;
        d->prev_frame_offset = p.frame_num_offset;
    }
    return H264_OK;
}

static int before(const H264Reference *a, const H264Reference *b,
                  const H264Picture *p, const H264Slice *s, unsigned list)
{
    if (a->long_index >= 0)
        return b->long_index >= 0 && a->long_index < b->long_index;
    if (b->long_index >= 0)
        return 1;
    if (s->type == H264_P) {
        uint32_t max = 1u << s->sps->frame_num_bits;
        return pic_num(a, p->frame_num, max) > pic_num(b, p->frame_num, max);
    }
    {
        int past_a = a->pic.poc < p->poc, past_b = b->pic.poc < p->poc;
        if (past_a != past_b)
            return list == 0 ? past_a : past_b;
        return past_a ? a->pic.poc > b->pic.poc : a->pic.poc < b->pic.poc;
    }
}

static H264Status modify_list(const H264Dpb *d, const H264Slice *s, unsigned l,
                             const H264Reference **list)
{
    uint32_t max = 1u << s->sps->frame_num_bits, predicted = s->frame_num;
    unsigned i;
    for (i = 0; i < s->mods[l]; ++i) {
        const H264Command *m = &s->modify[l][i];
        const H264Reference *target;
        unsigned j;
        int index;
        if (m->op == 2) {
            if (m->a >= H264_REFS)
                return H264_INVALID;
            index = ref_index(d, s->frame_num, max, 1, (int)m->a);
        } else {
            uint32_t delta = m->a + 1;
            int num;
            if (m->a >= max)
                return H264_INVALID;
            predicted = (m->op ? predicted + delta : predicted - delta) & (max - 1);
            num = (int)predicted - (predicted > s->frame_num ? (int)max : 0);
            index = ref_index(d, s->frame_num, max, 0, num);
        }
        if (index < 0 || d->ref[index].pic.non_existing)
            return H264_MISSING;
        target = &d->ref[index];
        for (j = i; j + 1 < s->refs[l] && list[j] != target; ++j)
            ;
        for (; j > i; --j)
            list[j] = list[j - 1];
        list[i] = target;
    }
    return H264_OK;
}

H264Status h264_slice_lists(const H264Dpb *d, const H264Picture *p,
                            const H264Slice *s, H264Lists *lists)
{
    unsigned l, i, count[2] = {0, 0};
    h264_zero(lists, sizeof(*lists));
    if (s->type == H264_I)
        return H264_OK;
    for (l = 0; l < (s->type == H264_B ? 2u : 1u); ++l) {
        for (i = 0; i < d->count; ++i) {
            const H264Reference *r = &d->ref[i];
            unsigned pos;
            if (s->type == H264_B && !s->sps->poc_type && r->pic.non_existing)
                continue;
            pos = count[l]++;
            while (pos && before(r, lists->ref[l][pos - 1], p, s, l)) {
                lists->ref[l][pos] = lists->ref[l][pos - 1];
                --pos;
            }
            lists->ref[l][pos] = r;
        }
    }
    if (count[1] > 1 && count[0] == count[1]) {
        for (i = 0; i < count[1] && lists->ref[0][i] == lists->ref[1][i]; ++i)
            ;
        if (i == count[1]) {
            const H264Reference *first = lists->ref[1][0];
            lists->ref[1][0] = lists->ref[1][1];
            lists->ref[1][1] = first;
        }
    }
    for (l = 0; l < 2; ++l) {
        H264Status status = modify_list(d, s, l, lists->ref[l]);
        if (status)
            return status;
    }
    return H264_OK;
}

static H264Status adaptive(H264Dpb *d, const H264Slice *s, H264Picture *p,
                           int *current_long, int *reset)
{
    uint32_t max = 1u << s->sps->frame_num_bits;
    unsigned i;
    for (i = 0; i < s->mmcos; ++i) {
        const H264Command *m = &s->mmco[i];
        int long_index = (int)m->b;
        int index;
        unsigned j;
        switch (m->op) {
        case 1:
        case 3:
            index = ref_index(d, s->frame_num, max, 0,
                              (int)s->frame_num - (int)m->a - 1);
            if (index < 0)
                return H264_MISSING;
            if (m->op == 1) {
                remove_ref(d, (unsigned)index);
            } else {
                int previous = ref_index(d, s->frame_num, max, 1, long_index);
                if (long_index > d->max_long_index || d->ref[index].pic.non_existing)
                    return H264_INVALID;
                d->ref[index].long_index = long_index;
                if (previous >= 0)
                    remove_ref(d, (unsigned)previous);
            }
            break;
        case 2:
            index = ref_index(d, s->frame_num, max, 1, long_index);
            if (index < 0)
                return H264_MISSING;
            remove_ref(d, (unsigned)index);
            break;
        case 4:
            d->max_long_index = long_index - 1;
            for (j = 0; j < d->count;) {
                if (d->ref[j].long_index > d->max_long_index)
                    remove_ref(d, j);
                else
                    ++j;
            }
            break;
        case 5:
            d->max_long_index = -1;
            d->count = 0;
            *reset = 1;
            break;
        case 6:
            if (long_index > d->max_long_index)
                return H264_INVALID;
            index = ref_index(d, s->frame_num, max, 1, long_index);
            if (index >= 0)
                remove_ref(d, (unsigned)index);
            *current_long = long_index;
            break;
        }
    }
    if (*reset) {
        int64_t top = (int64_t)p->top_poc - p->poc;
        int64_t bottom = (int64_t)p->bottom_poc - p->poc;
        if (!fits_i32(top) || !fits_i32(bottom))
            return H264_INVALID;
        p->top_poc = (int32_t)top;
        p->bottom_poc = (int32_t)bottom;
        p->poc = 0;
        p->frame_num = 0;
    }
    return H264_OK;
}

H264Status h264_picture_commit(H264Dpb *d, const H264Slice *s, const H264Picture *p)
{
    H264Dpb next = *d;
    H264Picture ref = *p;
    int long_index = -1, reset = 0;
    H264Status status = H264_OK;
    if (s->ref_idc) {
        if (s->idr) {
            next.count = 0;
            next.max_long_index = long_index = s->long_term ? 0 : -1;
        } else if (s->adaptive) {
            status = adaptive(&next, s, &ref, &long_index, &reset);
        } else {
            status = sliding_window(&next, s);
        }
        if (status)
            return status;
        if (next.count >= reference_limit(s))
            return H264_INVALID;
        add_ref(&next, &ref, long_index);
        next.prev_ref_frame_num = ref.frame_num;
        next.prev_poc_lsb = reset ? ref.top_poc : (int32_t)s->poc_lsb;
        next.prev_poc_msb = reset ? 0 : p->poc_msb;
    }
    next.prev_frame_offset = reset ? 0 : p->frame_num_offset;
    next.prev_frame_num = ref.frame_num;
    next.have_previous = 1;
    *d = next;
    return H264_OK;
}
