// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "h264.h"

#include <stddef.h>

#include "cabac_tables.inc"
#include "cavlc_tables.inc"

enum { P_SLICE, B_SLICE, I_SLICE };
enum { INTRA_NXN, PCM = 25 };
enum { REF0 = 1, REF1 = 2, DIRECT = 4 };

typedef struct {
    const uint8_t *data;
    uint32_t size, next;
    unsigned byte, left, zeros;
#ifdef TENSIX_VIDEO_RECONSTRUCT
    int unescaped;
#endif
    int bad;
} Bits;

typedef struct {
    uint8_t state[460];
    unsigned range, offset;
} Arithmetic;

typedef struct {
    H264State *s;
    H264Emit emit;
    void *opaque;
    const H264Sps *sps;
    const H264Pps *pps;
    Bits bits;
    Arithmetic cabac;
    H264Picture pic;
    uint32_t first, addr;
    unsigned ref_count[2];
    int lists[2][H264_REF_LIST];
    uint32_t modification[2][H264_REF_LIST][2];
    int16_t weight[2][H264_REF_LIST][3][2];
    int denom[2], disable, alpha, beta;
    int type, direct_spatial, cabac_id, qp, last_delta;
} Slice;

#ifdef TENSIX_VIDEO_RECONSTRUCT
static H264Mb *recon_neighbor(const Slice *sl, unsigned addr);
static void recon_slice(Slice *sl);
static void recon_mb(Slice *sl, const H264Mb *mb);
static void recon_pcm(Slice *sl, unsigned i, unsigned sample);
static uint8_t *recon_syntax(void *opaque);
static Slice *recon_slice_storage(void *opaque);
static H264Picture *recon_gap_storage(void *opaque);
static void recon_level(Slice *sl, int plane, int x, int y, int kind, int index, int level);
static H264Colocated *colocated(Slice *sl, int slot, unsigned cell, int write);
#endif

typedef struct {
    uint8_t x, y, w, h, use, group;
} Part;

static int min_int(int x, int y) { return x < y ? x : y; }
static int max_int(int x, int y) { return x > y ? x : y; }
static int clip(int v, int lo, int hi) { return min_int(max_int(v, lo), hi); }
static int abs_int(int v) { return v < 0 ? -v : v; }

static void clear(void *dst, size_t size)
{
    volatile uint8_t *p = (uint8_t *)dst;
    while (size--)
        *p++ = 0;
}

static void copy(void *dst, const void *src, size_t size)
{
    volatile uint8_t *out = (uint8_t *)dst;
    const uint8_t *in = (const uint8_t *)src;
    while (size--)
        *out++ = *in++;
}

/* Annex B and clause 7.3.1. Byte positions refer to the EBSP. */
static unsigned rbsp_byte(Bits *b)
{
    if (b->next >= b->size) {
        b->bad = 1;
        return 0;
    }
    unsigned v = b->data[b->next++];
#ifdef TENSIX_VIDEO_RECONSTRUCT
    if (b->unescaped)
        return v;
#endif
    if (b->zeros == 2) {
        if (v == 3) {
            b->zeros = 0;
            if (b->next >= b->size || b->data[b->next] > 3) {
                b->bad = 1;
                return 0;
            }
            v = b->data[b->next++];
        } else if (v < 3) {
            b->bad = 1;
            return 0;
        }
    }
    b->zeros = v == 0 ? b->zeros + 1 : 0;
    return v;
}

static unsigned bit(Bits *b)
{
    if (!b->left) {
        b->byte = rbsp_byte(b);
        b->left = 8;
    }
    return (b->byte >> --b->left) & 1u;
}

static uint32_t u(Bits *b, unsigned n)
{
    uint32_t v = 0;
    while (n--)
        v = (v << 1) | bit(b);
    return v;
}

static unsigned prefix(Bits *b, unsigned max)
{
    unsigned n = 0;
    while (!bit(b)) {
        if (b->bad || n == max) {
            b->bad = 1;
            return 0;
        }
        ++n;
    }
    return n;
}

static uint32_t ue(Bits *b)
{
    unsigned n = prefix(b, 31);
    return (UINT32_C(1) << n) - 1 + u(b, n);
}

static unsigned ue_max(Bits *b, unsigned limit)
{
    uint32_t v = ue(b);
    if (v > limit) {
        b->bad = 1;
        return 0;
    }
    return v;
}

static int32_t se(Bits *b)
{
    uint32_t v = ue(b);
    return v & 1 ? (int32_t)(1 + (v >> 1)) : -(int32_t)(v >> 1);
}

static int se_range(Bits *b, int lo, int hi)
{
    int32_t v = se(b);
    if (v < lo || v > hi) {
        b->bad = 1;
        return 0;
    }
    return v;
}

static int more_rbsp(const Bits *b)
{
    Bits scan = *b;
    if (scan.bad || (!scan.left && scan.next == scan.size))
        return 0;
    if (!bit(&scan))
        return 1;
    if (scan.left && (scan.byte & ((1u << scan.left) - 1)))
        return 1;
    while (scan.next < scan.size && !scan.bad)
        if (rbsp_byte(&scan))
            return 1;
    return 0;
}

static void trailing(Bits *b)
{
    if (!bit(b))
        b->bad = 1;
    while (b->left)
        if (bit(b))
            b->bad = 1;
    if (b->next != b->size)
        b->bad = 1;
}

static void scaling_list(Bits *b, H264Scaling *list, unsigned count)
{
    unsigned last = 8, next = 8;
    list->present = 1;
    for (unsigned i = 0; i < count; ++i) {
        if (next) {
            int delta = se_range(b, -128, 127);
            next = (last + (unsigned)delta) & 255;
            list->use_default |= i == 0 && next == 0;
        }
        if (next)
            last = next;
        list->values[i] = (uint8_t)last;
    }
}

static void hrd(Bits *b)
{
    unsigned cpb = ue_max(b, 31) + 1;
    u(b, 8);
    for (unsigned i = 0; i < cpb; ++i) {
        ue(b);
        ue(b);
        bit(b);
    }
    u(b, 20);
}

/* ITU-T H.264 (06/2026), Annex E.1. */
static void vui(Bits *b, H264Sps *sps)
{
    if (bit(b) && u(b, 8) == 255)
        u(b, 32);
    if (bit(b))
        bit(b);
    if (bit(b)) {
        u(b, 4);
        if (bit(b))
            u(b, 24);
    }
    if (bit(b)) {
        ue(b);
        ue(b);
    }
    if (bit(b)) {
        u(b, 32);
        u(b, 32);
        bit(b);
    }
    unsigned nal_hrd = bit(b);
    if (nal_hrd)
        hrd(b);
    unsigned vcl_hrd = bit(b);
    if (vcl_hrd)
        hrd(b);
    if (nal_hrd || vcl_hrd)
        bit(b);
    bit(b);
    if (bit(b)) {
        bit(b);
        for (unsigned i = 0; i < 4; ++i)
            ue(b);
        sps->restriction = 1;
        sps->reorder = (uint8_t)ue_max(b, 16);
        sps->buffering = (uint8_t)ue_max(b, 16);
        if (sps->reorder > sps->buffering)
            b->bad = 1;
    }
}

static int sps_nal(H264State *s, Bits *b)
{
    H264Sps p;
    clear(&p, sizeof(p));
    p.profile = (uint8_t)u(b, 8);
    if (p.profile != 66 && p.profile != 77 && p.profile != 100)
        return b->bad ? H264_INVALID : H264_UNSUPPORTED;
    p.constraints = (uint8_t)u(b, 8);
    if (p.constraints & 3)
        return H264_INVALID;
    p.level = (uint8_t)u(b, 8);
    unsigned id = ue_max(b, 31);
    if (p.profile == 100) {
        if (ue(b) != 1 || ue(b) != 0 || ue(b) != 0)
            return b->bad ? H264_INVALID : H264_UNSUPPORTED;
        p.transform_bypass = (uint8_t)bit(b);
        p.matrix_present = (uint8_t)bit(b);
        if (p.matrix_present)
            for (unsigned i = 0; i < 8; ++i)
                if (bit(b))
                    scaling_list(b, &p.scaling[i], i < 6 ? 16 : 64);
    }

    p.log_frame_num = (uint8_t)(ue_max(b, 12) + 4);
    p.poc_type = (uint8_t)ue_max(b, 2);
    if (p.poc_type == 0) {
        p.log_poc = (uint8_t)(ue_max(b, 12) + 4);
    } else if (p.poc_type == 1) {
        p.delta_zero = (uint8_t)bit(b);
        p.nonref_delta = se(b);
        p.bottom_delta = se(b);
        p.cycle = (uint8_t)ue_max(b, 255);
        int64_t sum = 0;
        for (unsigned i = 0; i < p.cycle; ++i) {
            p.cycle_delta[i] = se(b);
            sum += p.cycle_delta[i];
        }
        if (sum < INT32_MIN || sum > INT32_MAX)
            return H264_LIMIT;
        p.expected_delta = (int32_t)sum;
    }
    p.max_refs = (uint8_t)ue_max(b, 16);
    p.gaps = (uint8_t)bit(b);
    p.width = ue_max(b, 4095) + 1;
    p.height = ue_max(b, 4095) + 1;
    if (b->bad)
        return H264_INVALID;
    if (!bit(b))
        return b->bad ? H264_INVALID : H264_UNSUPPORTED;
    if (p.width > H264_MAX_MBS / p.height)
        return H264_LIMIT;
    p.direct8 = (uint8_t)bit(b);
    p.display_width = p.width * 16;
    p.display_height = p.height * 16;
    if (bit(b)) {
        unsigned l = ue_max(b, p.display_width / 2);
        unsigned r = ue_max(b, p.display_width / 2);
        unsigned t = ue_max(b, p.display_height / 2);
        unsigned bot = ue_max(b, p.display_height / 2);
        if ((l + r) * 2 >= p.display_width || (t + bot) * 2 >= p.display_height)
            return H264_INVALID;
        p.crop[0] = l; p.crop[1] = r; p.crop[2] = t; p.crop[3] = bot;
        p.display_width -= 2 * (l + r);
        p.display_height -= 2 * (t + bot);
    }
    if (bit(b))
        vui(b, &p);
    trailing(b);
    if (b->bad)
        return H264_INVALID;
    p.valid = 1;
    copy(&s->sps[id], &p, sizeof(p));
    return H264_OK;
}

static int pps_nal(H264State *s, Bits *b)
{
    H264Pps p;
    clear(&p, sizeof(p));
    unsigned id = ue_max(b, 255);
    p.sps = (uint8_t)ue_max(b, 31);
    if (b->bad)
        return H264_INVALID;
    if (!s->sps[p.sps].valid)
        return H264_REFERENCE;
    p.cabac = (uint8_t)bit(b);
    p.bottom_poc = (uint8_t)bit(b);
    if (ue(b))
        return H264_UNSUPPORTED;
    p.l0 = (uint8_t)(ue_max(b, 31) + 1);
    p.l1 = (uint8_t)(ue_max(b, 31) + 1);
    p.weighted = (uint8_t)bit(b);
    p.bipred = (uint8_t)u(b, 2);
    if (p.bipred > 2)
        return H264_INVALID;
    p.init_qp = (int8_t)(26 + se_range(b, -26, 25));
    se_range(b, -26, 25);
    p.chroma_qp[0] = p.chroma_qp[1] = (int8_t)se_range(b, -12, 12);
    p.deblock = (uint8_t)bit(b);
    p.constrained = (uint8_t)bit(b);
    p.redundant = (uint8_t)bit(b);
    if (more_rbsp(b)) {
        p.tx8 = (uint8_t)bit(b);
        p.matrix_present = (uint8_t)bit(b);
        if (p.matrix_present)
            for (unsigned i = 0; i < 6u + 2u * p.tx8; ++i)
                if (bit(b))
                    scaling_list(b, &p.scaling[i], i < 6 ? 16 : 64);
        p.chroma_qp[1] = (int8_t)se_range(b, -12, 12);
    }
    trailing(b);
    if (b->bad)
        return H264_INVALID;
    p.valid = 1;
    copy(&s->pps[id], &p, sizeof(p));
    return H264_OK;
}

static void list_modifications(Slice *sl)
{
    Bits *b = &sl->bits;
    for (int list = 0; list < (sl->type == B_SLICE ? 2 : 1); ++list) {
        if (!bit(b))
            continue;
        unsigned i = 0;
        for (;;) {
            unsigned idc = ue_max(b, 3);
            if (idc == 3 || b->bad)
                break;
            if (i >= sl->ref_count[list]) {
                b->bad = 1;
                break;
            }
            sl->modification[list][i][0] = idc + 1;
            sl->modification[list][i++][1] = ue(b);
        }
    }
}

static void weight_table(Slice *sl)
{
    Bits *b = &sl->bits;
    sl->denom[0] = (int)ue_max(b, 7);
    sl->denom[1] = (int)ue_max(b, 7);
    for (int list = 0; list < (sl->type == B_SLICE ? 2 : 1); ++list)
        for (unsigned i = 0; i < sl->ref_count[list]; ++i) {
            for (int c = 0; c < 3; ++c)
                sl->weight[list][i][c][0] = (int16_t)(1 << sl->denom[c != 0]);
            for (int group = 0; group < 2; ++group)
                if (bit(b))
                    for (int c = group; c < (group ? 3 : 1); ++c) {
                        sl->weight[list][i][c][0] = (int16_t)se_range(b, -128, 127);
                        sl->weight[list][i][c][1] = (int16_t)se_range(b, -128, 127);
                    }
        }
}

static void marking(Slice *sl)
{
    H264Picture *p = &sl->pic;
    Bits *b = &sl->bits;
    if (p->idr) {
        p->discard_prior = bit(b);
        p->long_term = bit(b);
        return;
    }
    p->adaptive = bit(b);
    if (!p->adaptive)
        return;
    for (unsigned i = 0; i <= H264_MAX_MMCO; ++i) {
        unsigned op = ue_max(b, 6);
        if (!op || b->bad)
            return;
        if (i == H264_MAX_MMCO) {
            b->bad = 1;
            return;
        }
        H264Mmco *m = &p->mark[i];
        m->op = op;
        if (op == 1 || op == 3)
            m->a = ue_max(b, (1u << sl->sps->log_frame_num) - 1);
        if (op == 2 || op == 6)
            m->a = ue_max(b, 15);
        if (op == 3)
            m->b = ue_max(b, 15);
        if (op == 4)
            m->a = ue_max(b, 16);
        if (op == 5)
            p->mmco5 = 1;
    }
}

static int slice_header(Slice *sl, unsigned nal, unsigned ref, unsigned *redundant)
{
    Bits *b = &sl->bits;
    H264Picture *p = &sl->pic;
    sl->first = ue(b);
    sl->type = (int)(ue_max(b, 9) % 5);
    if (sl->type > I_SLICE)
        return H264_UNSUPPORTED;
    p->pps = ue_max(b, 255);
    if (b->bad)
        return H264_INVALID;
    sl->pps = &sl->s->pps[p->pps];
    if (!sl->pps->valid)
        return H264_REFERENCE;
    sl->sps = &sl->s->sps[sl->pps->sps];
    const H264Sps *sps = sl->sps;
    const H264Pps *pps = sl->pps;
    p->number = (int32_t)u(b, sps->log_frame_num);
    p->idr = nal == 5;
    p->priority = ref;
    p->ref = ref != 0;
    if (p->idr) {
        if (p->number || !ref || sl->type != I_SLICE)
            return H264_INVALID;
        p->idr_id = ue_max(b, 65535);
    }
    if (sps->poc_type == 0) {
        p->poc_lsb = (int32_t)u(b, sps->log_poc);
        if (pps->bottom_poc)
            p->delta_bottom = se(b);
    } else if (sps->poc_type == 1 && !sps->delta_zero) {
        p->delta[0] = se(b);
        if (pps->bottom_poc)
            p->delta[1] = se(b);
    }
    if (pps->redundant)
        *redundant = ue_max(b, 127);
    if (sl->type == B_SLICE)
        sl->direct_spatial = (int)bit(b);
    if (sl->type != I_SLICE) {
        sl->ref_count[0] = pps->l0;
        sl->ref_count[1] = sl->type == B_SLICE ? pps->l1 : 0;
        if (bit(b)) {
            sl->ref_count[0] = ue_max(b, 31) + 1;
            if (sl->type == B_SLICE)
                sl->ref_count[1] = ue_max(b, 31) + 1;
        }
        list_modifications(sl);
    }
    if ((pps->weighted && sl->type == P_SLICE) || (pps->bipred == 1 && sl->type == B_SLICE))
        weight_table(sl);
    if (ref)
        marking(sl);
    sl->cabac_id = pps->cabac && sl->type != I_SLICE ? (int)ue_max(b, 2) + 1 : 0;
    sl->qp = pps->init_qp + se_range(b, -51, 51);
    if (sl->qp < 0 || sl->qp > 51)
        return H264_INVALID;
    sl->disable = pps->deblock ? (int)ue_max(b, 2) : 0;
    if (pps->deblock && sl->disable != 1) {
        sl->alpha = 2 * se_range(b, -6, 6);
        sl->beta = 2 * se_range(b, -6, 6);
    }
    return b->bad ? H264_INVALID : H264_OK;
}

static int frame_num_wrap(const H264Reference *r, int number, int modulo)
{
    return r->number > number ? r->number - modulo : r->number;
}

static void empty_dpb(H264State *s)
{
    for (int i = 0; i < H264_DPB; ++i)
        s->dpb[i].used = 0;
    s->max_long = -1;
}

static int free_slot(const H264State *s)
{
    for (int i = 0; i < H264_DPB; ++i)
        if (!s->dpb[i].used)
            return i;
    return -1;
}

static int find_reference(const H264State *s, int number, int current,
                          int modulo, int is_long)
{
    for (int i = 0; i < H264_DPB; ++i) {
        const H264Reference *r = &s->dpb[i];
        if (!r->used)
            continue;
        if (is_long ? r->long_index == number
                    : r->long_index < 0 && frame_num_wrap(r, current, modulo) == number)
            return i;
    }
    return -1;
}

static int sliding_window(H264State *s, unsigned capacity, int number, int modulo)
{
    unsigned count = 0;
    int oldest = -1, oldest_num = 0;
    for (int i = 0; i < H264_DPB; ++i) {
        const H264Reference *r = &s->dpb[i];
        if (!r->used)
            continue;
        ++count;
        if (r->long_index >= 0)
            continue;
        int wrap = frame_num_wrap(r, number, modulo);
        if (oldest < 0 || wrap < oldest_num) {
            oldest = i;
            oldest_num = wrap;
        }
    }
    if (count < capacity)
        return H264_OK;
    if (count > capacity || oldest < 0)
        return H264_REFERENCE;
    s->dpb[oldest].used = 0;
    return H264_OK;
}

/* ITU-T H.264, clause 8.2.1. Use wide arithmetic for signed POC offsets. */
static int picture_order(H264State *s, const H264Sps *sps, H264Picture *p)
{
    int64_t top, bottom;
    int64_t offset = p->idr ? 0 : (int64_t)s->prev_offset
                                   + (s->prev_num > p->number ? 1 << sps->log_frame_num : 0);
    int64_t abs_frame = offset + p->number;
    if (abs_frame > INT32_MAX)
        return H264_LIMIT;
    p->frame_offset = (int32_t)offset;
    if (!sps->poc_type) {
        int max_poc = 1 << sps->log_poc;
        int64_t msb = p->idr ? 0 : s->prev_ref_msb;
        int64_t lsb = p->idr ? 0 : s->prev_ref_lsb;
        int64_t diff = (int64_t)p->poc_lsb - lsb;
        if (diff <= -max_poc / 2)
            msb += max_poc;
        else if (diff > max_poc / 2)
            msb -= max_poc;
        if (msb < INT32_MIN || msb > INT32_MAX)
            return H264_LIMIT;
        p->poc_msb = (int32_t)msb;
        top = msb + p->poc_lsb;
        bottom = top + p->delta_bottom;
    } else if (sps->poc_type == 1) {
        int n = sps->cycle ? (int)abs_frame : 0;
        int64_t expected = 0;
        if (!p->ref && n)
            --n;
        if (n > 0) {
            expected = (int64_t)((n - 1) / sps->cycle) * sps->expected_delta;
            int end = (n - 1) % sps->cycle;
            for (int i = 0; i <= end; ++i)
                expected += sps->cycle_delta[i];
        }
        if (!p->ref)
            expected += sps->nonref_delta;
        top = expected + p->delta[0];
        bottom = top + sps->bottom_delta + p->delta[1];
    } else {
        top = bottom = p->idr ? 0 : 2 * abs_frame - !p->ref;
    }
    if (top < INT32_MIN || top > INT32_MAX || bottom < INT32_MIN || bottom > INT32_MAX)
        return H264_LIMIT;
    p->top = (int32_t)top;
    p->bottom = (int32_t)bottom;
    p->poc = min_int(p->top, p->bottom);
    return H264_OK;
}

static void output(Slice *sl, char type, const int32_t *v, uint32_t n)
{
    if (sl->emit && !sl->bits.bad && !sl->s->status && sl->emit(sl->opaque, type, v, n))
        sl->s->status = H264_STOPPED;
}

static int start_picture(Slice *sl)
{
    H264State *s = sl->s;
    const H264Sps *sps = sl->sps;
    H264Picture *p = &sl->pic;
    int modulo = 1 << sps->log_frame_num;
    unsigned max_refs = max_int(1, sps->max_refs);
    if (s->frame >= INT32_MAX)
        return H264_LIMIT;
    if (p->idr)
        empty_dpb(s);
    if (!p->idr && s->have_picture && s->prev_ref_num >= 0 &&
        p->number != s->prev_ref_num && p->number != (s->prev_ref_num + 1) % modulo) {
        if (!sps->gaps)
            return H264_REFERENCE;
        for (int n = (s->prev_ref_num + 1) % modulo; n != p->number; n = (n + 1) % modulo) {
            int status = sliding_window(s, max_refs, n, modulo);
            int slot = free_slot(s);
            if (status || slot < 0)
                return H264_REFERENCE;
            H264Reference *r = &s->dpb[slot];
#ifdef TENSIX_VIDEO_RECONSTRUCT
            H264Picture *gap = recon_gap_storage(sl->opaque);
#else
            H264Picture local_gap;
            H264Picture *gap = &local_gap;
#endif
            clear(gap, sizeof(*gap));
            gap->number = n;
            gap->ref = 1;
            if (sps->poc_type) {
                status = picture_order(s, sps, gap);
                if (status)
                    return status;
                s->prev_offset = gap->frame_offset;
                s->prev_num = n;
            }
            r->poc = sps->poc_type ? gap->poc : INT32_MIN;
            r->used = r->missing = 1;
            r->long_index = -1;
            r->number = n;
            r->id = 0;
        }
    }
    int status = picture_order(s, sps, p);
    if (status)
        return status;
    int slot = free_slot(s);
    if (slot < 0)
        return H264_REFERENCE;
    s->slot = (uint32_t)slot;
    s->next_mb = 0;
    s->active = 1;
    copy(&s->pic, p, sizeof(*p));
    H264Reference *r = &s->dpb[slot];
    r->id = s->frame + 1;
    r->width = sps->width;
    r->height = sps->height;
    r->missing = 0;
    r->long_index = -1;
    const int32_t data[] = {(int32_t)s->frame, (int32_t)(16 * sps->width),
        (int32_t)(16 * sps->height), (int32_t)sps->display_width, (int32_t)sps->display_height,
        (int32_t)sps->profile, p->number, p->poc, (int32_t)p->idr, (int32_t)p->ref};
    output(sl, 'F', data, sizeof(data) / sizeof(data[0]));
    return s->status;
}

static int end_picture(Slice *sl)
{
    H264State *s = sl->s;
    H264Picture *p = &s->pic;
    H264Reference *cur = &s->dpb[s->slot];
    int modulo = 1 << sl->sps->log_frame_num, long_id = -1;

    if (p->ref) {
        if (p->idr) {
            if (p->long_term)
                s->max_long = long_id = 0;
        } else if (!p->adaptive) {
            int status = sliding_window(s, max_int(1, sl->sps->max_refs), p->number, modulo);
            if (status)
                return status;
        } else {
            for (unsigned i = 0; i < H264_MAX_MMCO && p->mark[i].op; ++i) {
                const H264Mmco *m = &p->mark[i];
                int slot = -1;
                if (m->op == 1 || m->op == 3)
                    slot = find_reference(s, p->number - ((int)m->a + 1), p->number, modulo, 0);
                if (m->op == 2)
                    slot = find_reference(s, (int)m->a, p->number, modulo, 1);
                if (m->op <= 3 && slot < 0)
                    return H264_REFERENCE;
                if (m->op == 1 || m->op == 2) {
                    s->dpb[slot].used = 0;
                } else if (m->op == 3 || m->op == 6) {
                    int index = (int)(m->op == 3 ? m->b : m->a);
                    if (index > s->max_long)
                        return H264_INVALID;
                    int old = find_reference(s, index, p->number, modulo, 1);
                    if (old >= 0)
                        s->dpb[old].used = 0;
                    if (m->op == 3) {
                        if (s->dpb[slot].missing)
                            return H264_REFERENCE;
                        s->dpb[slot].long_index = index;
                    } else {
                        long_id = index;
                    }
                } else if (m->op == 4) {
                    s->max_long = (int)m->a - 1;
                    for (int j = 0; j < H264_DPB; ++j)
                        if (s->dpb[j].long_index > s->max_long)
                            s->dpb[j].used = 0;
                } else {
                    empty_dpb(s);
                    long_id = -1;
                }
            }
        }
        cur->number = p->mmco5 ? 0 : p->number;
        cur->poc = p->mmco5 ? 0 : p->poc;
        cur->long_index = long_id;
        cur->used = 1;
        s->prev_ref_num = cur->number;
        s->prev_ref_msb = p->mmco5 ? 0 : p->poc_msb;
        int64_t lsb = p->mmco5 ? (int64_t)p->top - p->poc : p->poc_lsb;
        if (lsb > INT32_MAX)
            return H264_LIMIT;
        s->prev_ref_lsb = (int32_t)lsb;
    }
    s->prev_num = p->mmco5 ? 0 : p->number;
    s->prev_offset = p->mmco5 ? 0 : p->frame_offset;
    s->have_picture = 1;
    s->active = 0;
    ++s->frame;
    return H264_OK;
}

static int list_before(const Slice *sl, int list, int a, int b)
{
    const H264Reference *ra = &sl->s->dpb[a], *rb = &sl->s->dpb[b];
    if (ra->long_index >= 0 || rb->long_index >= 0)
        return ra->long_index < rb->long_index;
    if (sl->type == P_SLICE) {
        int modulo = 1 << sl->sps->log_frame_num, n = sl->pic.number;
        return frame_num_wrap(ra, n, modulo) > frame_num_wrap(rb, n, modulo);
    }
    int pa = ra->poc < sl->pic.poc, pb = rb->poc < sl->pic.poc;
    if (pa != pb)
        return pa != list;
    return pa ? ra->poc > rb->poc : ra->poc < rb->poc;
}

static int reference_lists(Slice *sl)
{
    int length[2] = {0,0};
    int count = sl->type == B_SLICE ? 2 : sl->type == P_SLICE;
    for (int list = 0; list < count; ++list) {
        int *ids = sl->lists[list];
        for (int i = 0; i < H264_REF_LIST; ++i)
            ids[i] = -1;
        for (int i = 0; i < H264_DPB; ++i) {
            if (!sl->s->dpb[i].used)
                continue;
            int at = length[list]++;
            while (at && list_before(sl, list, i, ids[at - 1])) {
                ids[at] = ids[at - 1];
                --at;
            }
            ids[at] = i;
        }
    }
    if (count == 2 && length[0] > 1) {
        int equal = 1;
        for (int i = 0; i < length[0]; ++i)
            equal &= sl->lists[0][i] == sl->lists[1][i];
        if (equal) {
            int swap = sl->lists[1][0];
            sl->lists[1][0] = sl->lists[1][1];
            sl->lists[1][1] = swap;
        }
    }
    int modulo = 1 << sl->sps->log_frame_num;
    for (int list = 0; list < count; ++list) {
        int pred = sl->pic.number;
        int *ids = sl->lists[list];
        for (unsigned i = 0; i < sl->ref_count[list] && sl->modification[list][i][0]; ++i) {
            unsigned op = sl->modification[list][i][0];
            uint32_t a = sl->modification[list][i][1];
            int number = (int)a;
            if (op != 3) {
                if (a >= (unsigned)modulo)
                    return H264_INVALID;
                int delta = (int)a + 1;
                pred = (pred + modulo + (op == 1 ? -delta : delta)) % modulo;
                number = pred > sl->pic.number ? pred - modulo : pred;
            } else if (a > 15) {
                return H264_INVALID;
            }
            int slot = find_reference(sl->s, number, sl->pic.number, modulo, op == 3);
            if (slot < 0 || sl->s->dpb[slot].missing)
                return H264_REFERENCE;
            int end = min_int((int)sl->ref_count[list], length[list] + 1);
            for (int j = end; j > (int)i; --j)
                ids[j] = ids[j - 1];
            ids[i] = slot;
            int written = (int)i + 1;
            for (int j = written; j <= end; ++j)
                if (ids[j] != slot)
                    ids[written++] = ids[j];
            while (written < H264_REF_LIST)
                ids[written++] = -1;
            length[list] = end;
        }
    }
    return H264_OK;
}

static H264Mb *neighbor(Slice *sl, int x, int y, int span, int *cell)
{
    int w = (int)sl->sps->width;
    int mx = (int)(sl->addr % sl->sps->width);
    int my = (int)(sl->addr / sl->sps->width);
    if (x < 0) {
        --mx;
        x += span;
    } else if (x >= span) {
        ++mx;
        x -= span;
    }
    if (y < 0) {
        --my;
        y += span;
    } else if (y >= span) {
        ++my;
        y -= span;
    }
    if (my < 0 || mx < 0 || mx >= w)
        return 0;
    unsigned addr = (unsigned)(my * w + mx);
    if (addr > sl->addr || addr < sl->first)
        return 0;
    *cell = span * y + x;
#ifdef TENSIX_VIDEO_RECONSTRUCT
    return recon_neighbor(sl, addr);
#else
    return &sl->s->mb[addr];
#endif
}

/* ITU-T H.264, clauses 9.3.1 and 9.3.3.2. */
static int floor_shift(int v, unsigned n)
{
    return v >= 0 ? v >> n : -1 - ((-1 - v) >> n);
}

static void start_arithmetic(Slice *sl)
{
    sl->cabac.range = 510;
    sl->cabac.offset = u(&sl->bits, 9);
    if (sl->cabac.offset >= 510)
        sl->bits.bad = 1;
}

static void init_arithmetic(Slice *sl)
{
    for (int i = 0; i < 460; ++i) {
        const int8_t *mn = VIDEO_L1_TABLE(cabac_init)[i] + 2 * sl->cabac_id;
        int pre = clip(floor_shift(mn[0] * sl->qp, 4) + mn[1], 1, 126);
        sl->cabac.state[i] = (uint8_t)(pre < 64 ? 2 * (63 - pre) : 2 * (pre - 64) + 1);
    }
    start_arithmetic(sl);
}

static void renormalize(Slice *sl)
{
    while (sl->cabac.range < 256) {
        sl->cabac.range <<= 1;
        sl->cabac.offset = (sl->cabac.offset << 1) | bit(&sl->bits);
    }
}

static unsigned decision(Slice *sl, int ctx)
{
    Arithmetic *a = &sl->cabac;
    unsigned state = a->state[ctx] >> 1, mps = a->state[ctx] & 1u;
    unsigned lps = range_lps[state][(a->range >> 6) & 3];
    unsigned result = mps;
    a->range -= lps;
    if (a->offset >= a->range) {
        a->offset -= a->range;
        a->range = lps;
        result ^= 1;
        mps ^= state == 0;
        state = transition_lps[state];
    } else {
        state = transition_mps[state];
    }
    a->state[ctx] = (uint8_t)(2 * state + mps);
    renormalize(sl);
    return result;
}

static unsigned bypass(Slice *sl)
{
    Arithmetic *a = &sl->cabac;
    a->offset = (a->offset << 1) | bit(&sl->bits);
    if (a->offset < a->range)
        return 0;
    a->offset -= a->range;
    return 1;
}

static unsigned terminate(Slice *sl)
{
    sl->cabac.range -= 2;
    if (sl->cabac.offset >= sl->cabac.range)
        return 1;
    renormalize(sl);
    return 0;
}

static int exp_bypass(Slice *sl, int k)
{
    int result = 0;
    while (bypass(sl)) {
        if (k == 23 || sl->bits.bad) {
            sl->bits.bad = 1;
            return 0;
        }
        result += 1 << k++;
    }
    while (k)
        result += (int)bypass(sl) << --k;
    return result;
}

static int intra_type(Slice *sl, int base, int adjacent)
{
    if (!decision(sl, base + adjacent))
        return 0;
    if (terminate(sl))
        return PCM;
    int full = base == 3;
    int luma = (int)decision(sl, base + (full ? 3 : 1));
    int chroma = (int)decision(sl, base + (full ? 4 : 2));
    if (chroma)
        chroma += (int)decision(sl, base + (full ? 5 : 2));
    int mode = 2 * (int)decision(sl, base + (full ? 6 : 3));
    mode += (int)decision(sl, base + (full ? 7 : 3));
    return 1 + 12 * luma + 4 * chroma + mode;
}

static int macroblock_type(Slice *sl, const H264Mb *a, const H264Mb *b)
{
    if (!sl->pps->cabac)
        return (int)ue_max(&sl->bits, sl->type == I_SLICE ? 25 : sl->type == P_SLICE ? 30 : 48);
    if (sl->type == I_SLICE)
        return intra_type(sl, 3, (a && a->intra != 1) + (b && b->intra != 1));
    if (sl->type == P_SLICE) {
        if (decision(sl, 14))
            return 5 + intra_type(sl, 17, 0);
        if (!decision(sl, 15))
            return decision(sl, 16) ? 3 : 0;
        return decision(sl, 17) ? 1 : 2;
    }

    int ctx = (a && !a->skipped && a->type != 0) + (b && !b->skipped && b->type != 0);
    if (!decision(sl, 27 + ctx))
        return 0;
    if (!decision(sl, 30))
        return 1 + (int)decision(sl, 32);
    unsigned tail = decision(sl, 31);
    for (int i = 0; i < 3; ++i)
        tail = 2 * tail + decision(sl, 32);
    if (tail < 8)
        return 3 + (int)tail;
    if (tail == 13)
        return 23 + intra_type(sl, 32, 0);
    if (tail >= 14)
        return tail == 14 ? 11 : 22;
    return 12 + 2 * ((int)tail - 8) + (int)decision(sl, 32);
}

static int sub_type(Slice *sl)
{
    if (!sl->pps->cabac)
        return (int)ue_max(&sl->bits, sl->type == P_SLICE ? 3 : 12);
    if (sl->type == P_SLICE) {
        if (decision(sl, 21))
            return 0;
        if (!decision(sl, 22))
            return 1;
        return decision(sl, 23) ? 2 : 3;
    }
    if (!decision(sl, 36))
        return 0;
    if (!decision(sl, 37))
        return 1 + (int)decision(sl, 39);
    int base = 3;
    if (decision(sl, 38)) {
        if (decision(sl, 39))
            return 11 + (int)decision(sl, 39);
        base = 7;
    }
    base += 2 * (int)decision(sl, 39);
    return base + (int)decision(sl, 39);
}

static unsigned tx8_flag(Slice *sl, const H264Mb *a, const H264Mb *b)
{
    int ctx = (a && a->tx8) + (b && b->tx8);
    return sl->pps->cabac ? decision(sl, 399 + ctx) : bit(&sl->bits);
}

static int mode_neighbor(Slice *sl, int x, int y)
{
    int i;
    const H264Mb *mb = neighbor(sl, x, y, 4, &i);
    if (!mb || (sl->pps->constrained && !mb->intra))
        return -1;
    return mb->intra == 1 ? mb->cell[i].mode : 2;
}

static void intra_prediction(Slice *sl, H264Mb *m, int intra,
                             const H264Mb *a, const H264Mb *b)
{
    if (intra == INTRA_NXN) {
        if (sl->pps->tx8)
            m->tx8 = (int8_t)tx8_flag(sl, a, b);
        for (int group = 0; group < 4; ++group) {
            int step = m->tx8 ? 2 : 1;
            int gx = (group & 1) * 2, gy = (group >> 1) * 2;
            for (int dy = 0; dy < 2; dy += step)
                for (int dx = 0; dx < 2; dx += step) {
                    int x = gx + dx, y = gy + dy;
                    int prev = min_int(mode_neighbor(sl, x - 1, y), mode_neighbor(sl, x, y - 1));
                    if (prev < 0)
                        prev = 2;
                    int mode = prev;
                    if (sl->pps->cabac) {
                        if (!decision(sl, 68)) {
                            int rem = 0;
                            for (int i = 0; i < 3; ++i)
                                rem |= (int)decision(sl, 69) << i;
                            mode = rem + (rem >= prev);
                        }
                    } else if (!bit(&sl->bits)) {
                        int rem = (int)u(&sl->bits, 3);
                        mode = rem + (rem >= prev);
                    }
                    for (int j = 0; j < step; ++j)
                        for (int i = 0; i < step; ++i)
                            m->cell[4 * (y + j) + x + i].mode = (int8_t)mode;
                }
        }
    } else {
        for (int i = 0; i < 16; ++i)
            m->cell[i].mode = (int8_t)((intra - 1) & 3);
    }

    if (!sl->pps->cabac) {
        m->chroma = (int8_t)ue_max(&sl->bits, 3);
    } else {
        int ctx = (a && a->intra && !a->pcm && a->chroma) +
                  (b && b->intra && !b->pcm && b->chroma);
        m->chroma = 0;
        if (decision(sl, 64 + ctx)) {
            m->chroma = 1;
            while (m->chroma < 3 && decision(sl, 67))
                ++m->chroma;
        }
    }
}

/* Macroblock and sub-macroblock geometry, H.264 Tables 7-13 through 7-16. */
static int partitions(Slice *sl, int type, Part parts[16], Part groups[4], int *ng)
{
    static const uint8_t b_use[9][2] = {
        {REF0,REF0}, {REF1,REF1}, {REF0,REF1}, {REF1,REF0},
        {REF0,3}, {REF1,3}, {3,REF0}, {3,REF1}, {3,3}
    };
    static const uint8_t b_sub[13][3] = {
        {2,2,DIRECT}, {2,2,REF0}, {2,2,REF1}, {2,2,3},
        {2,1,REF0}, {1,2,REF0}, {2,1,REF1}, {1,2,REF1},
        {2,1,3}, {1,2,3}, {1,1,REF0}, {1,1,REF1}, {1,1,3},
    };
    static const uint8_t p_sub[4][2] = {{2,2}, {2,1}, {1,2}, {1,1}};
    int p = sl->type == P_SLICE;
    int split = p ? type >= 3 : type == 22 || type == 0;
    int n = 0;
    if (split) {
        int sub[4];
        *ng = 4;
        for (int i = 0; i < 4; ++i)
            sub[i] = !p && type == 0 ? 0 : sub_type(sl);
        for (int i = 0; i < 4; ++i) {
            int x = (i & 1) * 2, y = (i >> 1) * 2, t = sub[i];
            int use = p ? REF0 : b_sub[t][2];
            int w = p ? p_sub[t][0] : b_sub[t][0], h = p ? p_sub[t][1] : b_sub[t][1];
            if (use == DIRECT && !sl->sps->direct8)
                w = h = 1;
            groups[i] = (Part){(uint8_t)x,(uint8_t)y,2,2,(uint8_t)use,(uint8_t)i};
            for (int dy = 0; dy < 2; dy += h)
                for (int dx = 0; dx < 2; dx += w)
                    parts[n++] = (Part){(uint8_t)(x+dx),(uint8_t)(y+dy),
                        (uint8_t)w,(uint8_t)h,(uint8_t)use,(uint8_t)i};
        }
        return n;
    }
    int two = p ? type > 0 : type >= 4;
    *ng = two ? 2 : 1;
    int vertical = p ? type == 2 : type & 1;
    for (int i = 0; i < *ng; ++i) {
        int use = p ? REF0 : two ? b_use[(type - 4) / 2][i] : type;
        int w = two && vertical ? 2 : 4, h = two && !vertical ? 2 : 4;
        Part part = {(uint8_t)(vertical ? w * i : 0),(uint8_t)(vertical ? 0 : h * i),
                     (uint8_t)w,(uint8_t)h,(uint8_t)use,(uint8_t)i};
        groups[i] = part;
        parts[n++] = part;
    }
    return n;
}

static const H264Cell *cell_at(Slice *sl, int x, int y)
{
    int i;
    const H264Mb *m = neighbor(sl, x, y, 4, &i);
    return m ? &m->cell[i] : 0;
}

static int ref_idx(Slice *sl, Part p, int list)
{
    unsigned limit = sl->ref_count[list] - 1;
    if (!limit)
        return 0;
    if (!sl->pps->cabac)
        return limit == 1 ? (int)(1u - bit(&sl->bits)) : (int)ue_max(&sl->bits, limit);
    const H264Cell *a = cell_at(sl, p.x - 1, p.y), *b = cell_at(sl, p.x, p.y - 1);
    int ctx = (a && !a->direct && a->ref[list] > 0) + 2 * (b && !b->direct && b->ref[list] > 0);
    unsigned value = 0;
    while (decision(sl, 54 + ctx)) {
        ctx = value ? 5 : 4;
        if (++value > limit || sl->bits.bad) {
            sl->bits.bad = 1;
            return 0;
        }
    }
    return (int)value;
}

static int mvd(Slice *sl, Part p, int list, int y_component)
{
    if (!sl->pps->cabac)
        return se_range(&sl->bits, -32768, 32767);
    const H264Cell *a = cell_at(sl, p.x - 1, p.y), *b = cell_at(sl, p.x, p.y - 1);
    int sum = a ? (y_component ? a->dy[list] : a->dx[list]) : 0;
    sum += b ? (y_component ? b->dy[list] : b->dx[list]) : 0;
    int base = y_component ? 47 : 40;
    if (!decision(sl, base + (sum > 2) + (sum > 32)))
        return 0;
    int level = 1;
    while (level < 9 && decision(sl, base + min_int(level + 2, 6)))
        ++level;
    if (level == 9)
        level += exp_bypass(sl, 3);
    int value = bypass(sl) ? -level : level;
    if (value < -32768 || value > 32767)
        sl->bits.bad = 1;
    return value;
}

static const H264Cell *motion_neighbor(Slice *sl, int x, int y, int order)
{
    const H264Cell *c = cell_at(sl, x, y);
    if (c && x >= 0 && x < 4 && y >= 0 && y < 4 && c->order >= order)
        return 0;
    return c;
}

static void motion_candidates(Slice *sl, Part p, int order, const H264Cell *n[3])
{
    n[0] = motion_neighbor(sl, p.x - 1, p.y, order);
    n[1] = motion_neighbor(sl, p.x, p.y - 1, order);
    n[2] = motion_neighbor(sl, p.x + p.w, p.y - 1, order);
    if (!n[2])
        n[2] = motion_neighbor(sl, p.x - 1, p.y - 1, order);
}

static int median(int a, int b, int c)
{
    return max_int(min_int(a, b), min_int(max_int(a, b), c));
}

static H264Vector predict_mv(const H264Cell *const n[3], Part p, int list, int ref)
{
    H264Vector v[3];
    int r[3], matches = 0, match = 0;
    for (int i = 0; i < 3; ++i) {
        r[i] = n[i] ? n[i]->ref[list] : -1;
        v[i] = r[i] >= 0 ? n[i]->mv[list] : (H264Vector){0,0};
        if (r[i] == ref) {
            ++matches;
            match = i;
        }
    }

    int preferred = -1;
    if (p.w == 4 && p.h == 2)
        preferred = p.y ? 0 : 1;
    if (p.w == 2 && p.h == 4)
        preferred = p.x ? 2 : 0;
    if (preferred >= 0 && r[preferred] == ref)
        return v[preferred];
    if (!n[1] && !n[2])
        return v[0];
    if (matches == 1)
        return v[match];
    return (H264Vector){(int16_t)median(v[0].x,v[1].x,v[2].x),
                        (int16_t)median(v[0].y,v[1].y,v[2].y)};
}

static const H264Reference *get_ref(Slice *sl, int list, int ref)
{
    if (ref < 0 || ref >= (int)sl->ref_count[list])
        return 0;
    int slot = sl->lists[list][ref];
    if (slot < 0 || sl->s->dpb[slot].missing)
        return 0;
    return &sl->s->dpb[slot];
}

static int poc_difference(int32_t a, int32_t b)
{
    int64_t diff = (int64_t)a - b;
    return diff < -128 ? -128 : diff > 127 ? 127 : (int)diff;
}

static int direct_mv(Slice *sl, Part p, H264Cell *cell)
{
    const H264Reference *colpic = get_ref(sl, 1, 0);
    if (!colpic || colpic->width != sl->sps->width || colpic->height != sl->sps->height)
        return H264_REFERENCE;
    int idx = 4 * p.y + p.x;
    if (sl->sps->direct8)
        idx = 12 * (p.group >> 1) + 3 * (p.group & 1);
#ifdef TENSIX_VIDEO_RECONSTRUCT
    const H264Colocated *col = colocated(sl, sl->lists[1][0], (unsigned)idx, 0);
#else
    const H264Colocated *col = &colpic->block[sl->addr][idx];
#endif
    if (sl->direct_spatial) {
        Part whole = {0,0,4,4,DIRECT,0};
        const H264Cell *n[3];
        motion_candidates(sl, whole, 0, n);
        int col_zero = colpic->long_index < 0 && (col->identity & 1) &&
                       abs_int(col->mv.x) <= 1 && abs_int(col->mv.y) <= 1;
        for (int list = 0; list < 2; ++list) {
            int ref = -1;
            for (int i = 0; i < 3; ++i)
                if (n[i] && n[i]->ref[list] >= 0 && (ref < 0 || n[i]->ref[list] < ref))
                    ref = n[i]->ref[list];
            cell->ref[list] = (int8_t)ref;
            if (ref >= 0 && !(ref == 0 && col_zero))
                cell->mv[list] = predict_mv(n, whole, list, ref);
        }
        if (cell->ref[0] < 0 && cell->ref[1] < 0)
            cell->ref[0] = cell->ref[1] = 0;
    } else {
        unsigned identity = col->identity >> 1;
        int ref = 0;
        const H264Reference *pic = get_ref(sl, 0, ref);
        if (identity) {
            while ((!pic || pic->id != identity) && ++ref < (int)sl->ref_count[0])
                pic = get_ref(sl, 0, ref);
            if (ref >= (int)sl->ref_count[0])
                return H264_REFERENCE;
        }
        if (!pic)
            return H264_REFERENCE;
        cell->ref[0] = (int8_t)ref;
        cell->ref[1] = 0;
        int td = poc_difference(colpic->poc, pic->poc);
        if (!td || pic->long_index >= 0) {
            cell->mv[0] = col->mv;
        } else {
            int tb = poc_difference(sl->pic.poc, pic->poc);
            int tx = (16384 + abs_int(td / 2)) / td;
            int scale = clip(floor_shift(tb * tx + 32, 6), -1024, 1023);
            int x = floor_shift(scale * col->mv.x + 128, 8);
            int y = floor_shift(scale * col->mv.y + 128, 8);
            if (x < -32768 || x > 32767 || y < -32768 || y > 32767 ||
                x - col->mv.x < -32768 || x - col->mv.x > 32767 ||
                y - col->mv.y < -32768 || y - col->mv.y > 32767)
                return H264_INVALID;
            cell->mv[0] = (H264Vector){(int16_t)x,(int16_t)y};
            cell->mv[1] = (H264Vector){(int16_t)(x-col->mv.x),(int16_t)(y-col->mv.y)};
        }
    }
    cell->direct = 1;
    return H264_OK;
}

static void store_motion(H264Mb *mb, Part p, const H264Cell *v, int list)
{
    for (int dy = 0; dy < p.h; ++dy)
        for (int dx = 0; dx < p.w; ++dx) {
            H264Cell *c = &mb->cell[4 * (p.y + dy) + p.x + dx];
            c->ref[list] = v->ref[list];
            c->mv[list] = v->mv[list];
            c->dx[list] = v->dx[list];
            c->dy[list] = v->dy[list];
            c->direct = v->direct;
        }
}

static int wrap_component(int v)
{
    return (int)(((uint32_t)v + 32768u) & 65535u) - 32768;
}

static int inter_prediction(Slice *sl, H264Mb *mb, int type, int *allow_tx8)
{
    Part p[16], g[4];
    int groups;
    int n = partitions(sl, type, p, g, &groups);
    if (sl->bits.bad)
        return H264_INVALID;
    for (int i = 0; i < n; ++i) {
        Part part = p[i];
        *allow_tx8 &= part.w >= 2 && part.h >= 2;
        for (int dy = 0; dy < part.h; ++dy)
            for (int dx = 0; dx < part.w; ++dx)
                mb->cell[4 * (part.y + dy) + part.x + dx].order = (uint8_t)i;
        if (part.use == DIRECT) {
            H264Cell cell = {0};
            int status = direct_mv(sl, part, &cell);
            if (status)
                return status;
            store_motion(mb, part, &cell, 0);
            store_motion(mb, part, &cell, 1);
        }
    }
    int lists = sl->type == B_SLICE ? 2 : 1;
    for (int list = 0; list < lists; ++list)
        for (int i = 0; i < groups; ++i) {
            if (!(g[i].use & (1 << list)))
                continue;
            int ref = sl->type == P_SLICE && type == 4 ? 0 : ref_idx(sl, g[i], list);
            if (!get_ref(sl, list, ref))
                return H264_REFERENCE;
            for (int y = g[i].y; y < g[i].y + g[i].h; ++y)
                for (int x = g[i].x; x < g[i].x + g[i].w; ++x)
                    mb->cell[4 * y + x].ref[list] = (int8_t)ref;
        }
    for (int list = 0; list < lists; ++list)
        for (int i = 0; i < n; ++i) {
            Part part = p[i];
            if (!(part.use & (1 << list)))
                continue;
            int x = mvd(sl, part, list, 0), y = mvd(sl, part, list, 1);
            H264Cell cell = mb->cell[4 * part.y + part.x];
            int ref = cell.ref[list];
            const H264Cell *nbor[3];
            motion_candidates(sl, part, i, nbor);
            H264Vector pred = predict_mv(nbor, part, list, ref);
            cell.mv[list] = (H264Vector){(int16_t)wrap_component(pred.x+x),
                                         (int16_t)wrap_component(pred.y+y)};
            cell.dx[list] = (uint8_t)min_int(33, abs_int(x));
            cell.dy[list] = (uint8_t)min_int(33, abs_int(y));
            store_motion(mb, part, &cell, list);
        }
    return sl->bits.bad ? H264_INVALID : H264_OK;
}

static int skip_prediction(Slice *sl, H264Mb *mb)
{
    if (sl->type == B_SLICE) {
        int allow_tx = 0;
        return inter_prediction(sl, mb, 0, &allow_tx);
    }
    if (!get_ref(sl, 0, 0))
        return H264_REFERENCE;
    Part p = {0,0,4,4,REF0,0};
    const H264Cell *n[3];
    H264Cell cell = {0};
    motion_candidates(sl, p, 0, n);
    int zero = !n[0] || !n[1];
    for (int i = 0; i < 2 && !zero; ++i)
        zero = n[i]->ref[0] == 0 && !n[i]->mv[0].x && !n[i]->mv[0].y;
    if (!zero)
        cell.mv[0] = predict_mv(n, p, 0, 0);
    store_motion(mb, p, &cell, 0);
    return H264_OK;
}

static int cbp(Slice *sl, const H264Mb *m, const H264Mb *a, const H264Mb *b)
{
    if (!sl->pps->cabac)
        return coded_pattern[ue_max(&sl->bits, 47)][!m->intra];

    int pattern = 0;
    int left = a ? a->cbp : 15, above = b ? b->cbp : 15;
    for (int i = 0; i < 4; ++i) {
        int al = i & 1 ? (pattern >> (i - 1)) & 1 : (left >> (i + 1)) & 1;
        int ab = i & 2 ? (pattern >> (i - 2)) & 1 : (above >> (i + 2)) & 1;
        int ctx = 73 + !al + 2 * !ab;
        pattern |= (int)decision(sl, ctx) << i;
    }
    if (decision(sl, 77 + (left >= 16) + 2 * (above >= 16)))
        pattern += 16 + 16 * (int)decision(sl, 81 + (left >= 32) + 2 * (above >= 32));
    return pattern;
}

static int qp_delta(Slice *sl)
{
    if (!sl->pps->cabac)
        return se_range(&sl->bits, -26, 25);
    int code = 0, ctx = 60 + (sl->last_delta != 0);
    while (decision(sl, ctx)) {
        ctx = code ? 63 : 62;
        if (++code > 52 || sl->bits.bad) {
            sl->bits.bad = 1;
            return 0;
        }
    }
    if (code == 51)
        sl->bits.bad = 1;
    return code & 1 ? (code + 1) / 2 : -code / 2;
}

static unsigned lookup_vlc(Bits *b, const void *table, unsigned width, unsigned count)
{
    uint32_t code = 1;
    for (int n = 1; n <= 16 && !b->bad; ++n) {
        code = (code << 1) | bit(b);
        for (unsigned i = 0; i < count; ++i) {
            uint32_t v;
            if (width == 4)
                v = ((const uint32_t *)table)[i];
            else if (width == 2)
                v = ((const uint16_t *)table)[i];
            else
                v = ((const uint8_t *)table)[i];
            if (code == v)
                return i;
        }
    }
    b->bad = 1;
    return 0;
}

static int nonzero_context(Slice *sl, int plane, int x, int y)
{
    int i, span = plane ? 2 : 4;
    const H264Mb *a = neighbor(sl, x - 1, y, span, &i);
    int ca = a ? a->nz[plane][i] : 0;
    const H264Mb *b = neighbor(sl, x, y - 1, span, &i);
    int cb = b ? b->nz[plane][i] : 0;
    return a && b ? (ca + cb + 1) / 2 : ca + cb;
}

/* ITU-T H.264, clause 9.2. */
static int cavlc_residual(Slice *sl, int plane, int x, int y, int cat,
                          int32_t levels[64])
{
    Bits *b = &sl->bits;
    int max = cat == 3 ? 4 : cat == 1 || cat == 4 ? 15 : 16;
    int nc = nonzero_context(sl, plane, x, y);
    int table = cat == 3 ? 4 : (nc >= 2) + (nc >= 4) + (nc >= 8);
    unsigned token = lookup_vlc(b, VIDEO_L1_TABLE(coeff_token)[table], 4, 68);
    int count = (int)(token >> 2), trailing_ones = (int)(token & 3);
    if (count > max) {
        b->bad = 1;
        return 0;
    }
    if (!count)
        return 0;

    int32_t level[16];
    int suffix = count > 10 && trailing_ones < 3;
    for (int i = 0; i < count; ++i) {
        if (i < trailing_ones) {
            level[i] = bit(b) ? -1 : 1;
            continue;
        }
        int pre = (int)prefix(b, 28);
        int n = pre >= 15 ? pre - 3 : pre == 14 && !suffix ? 4 : suffix;
        int code = (min_int(15, pre) << suffix) + (int)u(b, (unsigned)n);
        if (pre >= 15 && !suffix)
            code += 15;
        if (pre >= 16)
            code += (1 << (pre - 3)) - 4096;
        if (i == trailing_ones && trailing_ones < 3)
            code += 2;
        level[i] = code & 1 ? -(code + 1) / 2 : (code + 2) / 2;
        if (!suffix)
            suffix = 1;
        if (suffix < 6 && abs_int(level[i]) > (3 << (suffix - 1)))
            ++suffix;
    }

    int zeros = 0;
    if (count < max) {
        if (cat == 3)
            zeros = (int)lookup_vlc(b, chroma_zeros[count - 1], 1, 4);
        else
            zeros = (int)lookup_vlc(b, VIDEO_L1_TABLE(total_zeros)[count - 1], 2, 16);
    }
    if (zeros > max - count) {
        b->bad = 1;
        return 0;
    }
    int pos = count + zeros - 1;
    for (int i = 0; i < count; ++i) {
        levels[pos--] = level[i];
        if (i + 1 == count || !zeros)
            continue;
        int run = (int)lookup_vlc(b, run_before[min_int(zeros, 7) - 1], 2, 15);
        if (run > zeros) {
            b->bad = 1;
            return 0;
        }
        zeros -= run;
        pos -= run;
    }
    return count;
}

static int coded_neighbor(Slice *sl, int plane, int x, int y, int cat, int intra)
{
    int i;
    const H264Mb *n;
    if (cat == 0 || cat == 3)
        n = neighbor(sl, x, y, 1, &i);
    else
        n = neighbor(sl, x, y, plane ? 2 : 4, &i);
    if (!n)
        return intra != 0;
    if (n->pcm)
        return 1;
    return cat == 0 || cat == 3 ? n->dc[plane] != 0 : n->nz[plane][i] != 0;
}

/* ITU-T H.264, Tables 9-34, 9-40 and 9-42. */
static int cabac_residual(Slice *sl, int plane, int x, int y, int cat,
                          int intra, int32_t levels[64])
{
    static const int category_offset[] = {0,15,29,44,47,0};
    static const int abs_offset[] = {0,10,20,30,39,0};
    static const int max_count[] = {16,15,16,4,15,64};
    if (cat != 5) {
        int a = coded_neighbor(sl, plane, x - 1, y, cat, intra);
        int b = coded_neighbor(sl, plane, x, y - 1, cat, intra);
        if (!decision(sl, 85 + 4 * cat + a + 2 * b))
            return 0;
    }
    int sig = cat == 5 ? 402 : 105 + category_offset[cat];
    int last = cat == 5 ? 417 : 166 + category_offset[cat];
    int abs_ctx = cat == 5 ? 426 : 227 + abs_offset[cat];
    int positions[64], n = 0, i;
    int max = max_count[cat];
    for (i = 0; i < max - 1; ++i) {
        int sig_inc = cat == 5 ? significance8[i][0] : i;
        int last_inc = cat == 5 ? significance8[i][1] : i;
        if (decision(sl, sig + sig_inc)) {
            positions[n++] = i;
            if (decision(sl, last + last_inc))
                break;
        }
    }
    if (i == max - 1)
        positions[n++] = i;

    int ones = 0, greater = 0;
    for (i = n - 1; i >= 0; --i) {
        int v = 1;
        if (decision(sl, abs_ctx + (greater ? 0 : min_int(4, 1 + ones)))) {
            int ctx = abs_ctx + 5 + min_int(cat == 3 ? 3 : 4, greater);
            v = 2;
            while (v < 15 && decision(sl, ctx))
                ++v;
            if (v == 15)
                v += exp_bypass(sl, 0);
            ++greater;
        } else {
            ++ones;
        }
        levels[positions[i]] = bypass(sl) ? -v : v;
    }
    return n;
}

/* ITU-T H.264, clauses 8.5.6 and 8.5.7, frame scans. */
static const uint8_t scan4[16] = {0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
static const uint8_t scan8[64] = {
     0, 1, 8,16, 9, 2, 3,10,17,24,32,25,18,11, 4, 5,
    12,19,26,33,40,48,41,34,27,20,13, 6, 7,14,21,28,
    35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,
    58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63,
};

static void emit_coefficients(Slice *sl, int plane, int x, int y, int kind,
                              const int32_t *levels, int start, int count, int step)
{
    int ny = (int)(sl->addr / sl->sps->width), nx = (int)(sl->addr % sl->sps->width);
    for (int j = 0; j < count; ++j) {
        if (!levels[j])
            continue;
        int index = start + j * step;
#ifdef TENSIX_VIDEO_RECONSTRUCT
        recon_level(sl, plane, x, y, kind, index, levels[j]);
#endif
        int pos = kind == 3 ? scan8[index] : kind == 0 && plane ? index : scan4[index];
        const int32_t v[] = {(int32_t)sl->s->frame,ny,nx,plane,4*y,4*x,kind,pos,levels[j]};
        output(sl, 'C', v, sizeof(v) / sizeof(v[0]));
    }
}

static int read_coefficients(Slice *sl, H264Mb *m, int plane, int x, int y, int cat,
                             int kind, int interleave)
{
    int32_t levels[64];
    clear(levels, sizeof(levels));
    int nc = sl->pps->cabac ? cabac_residual(sl, plane, x, y, cat, m->intra, levels)
                            : cavlc_residual(sl, plane, x, y, cat, levels);
    int skip_dc = cat == 1 || cat == 4;
    int count = cat == 3 ? 4 : cat == 5 ? 64 : 16 - skip_dc;
    if (interleave >= 0)
        emit_coefficients(sl, plane, x & ~1, y & ~1, 3, levels, interleave, count, 4);
    else
        emit_coefficients(sl, plane, x, y, kind, levels, skip_dc, count, 1);
    return nc;
}

static void residual(Slice *sl, H264Mb *m)
{
    int intra16 = m->intra == 2;
    if (intra16)
        m->dc[0] = (uint8_t)read_coefficients(sl, m, 0, 0, 0, 0, 0, -1);
    for (int group = 0; group < 4 && !sl->bits.bad && !sl->s->status; ++group) {
        if (!(m->cbp & (1 << group)))
            continue;
        int gx = 2 * (group & 1), gy = 2 * (group >> 1);
        if (m->tx8 && sl->pps->cabac) {
            int n = read_coefficients(sl, m, 0, gx, gy, 5, 3, -1);
            for (int j = 0; j < 4; ++j)
                m->nz[0][4 * (gy + (j >> 1)) + gx + (j & 1)] = (uint8_t)n;
        } else {
            for (int j = 0; j < 4; ++j) {
                int x = gx + (j & 1), y = gy + (j >> 1);
                int n = read_coefficients(sl, m, 0, x, y, intra16 ? 1 : 2,
                                          2, m->tx8 ? j : -1);
                m->nz[0][4 * y + x] = (uint8_t)n;
            }
        }
    }
    if (m->cbp >= 16)
        for (int plane = 1; plane <= 2; ++plane)
            m->dc[plane] = (uint8_t)read_coefficients(sl, m, plane, 0, 0, 3, 0, -1);
    if (m->cbp >= 32)
        for (int plane = 1; plane <= 2; ++plane)
            for (int i = 0; i < 4; ++i)
                m->nz[plane][i] = (uint8_t)read_coefficients(sl, m, plane, i & 1, i >> 1, 4, 2, -1);
}

static void pcm_samples(Slice *sl, H264Mb *m)
{
    while (sl->bits.left)
        if (bit(&sl->bits))
            sl->bits.bad = 1;
    for (unsigned i = 0; i < 384 && !sl->bits.bad; ++i) {
        unsigned sample = u(&sl->bits, 8);
#ifdef TENSIX_VIDEO_RECONSTRUCT
        recon_pcm(sl, i, sample);
#else
        (void)sample;
#endif
    }
    if (sl->pps->cabac)
        start_arithmetic(sl);
    m->pcm = 1;
    m->cbp = 47;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 16; ++j)
            m->nz[i][j] = 16;
}

static int emit_mb(Slice *sl, const H264Mb *mb)
{
    H264State *s = sl->s;
    int y = (int)(sl->addr / sl->sps->width), x = (int)(sl->addr % sl->sps->width);
    const int32_t v[] = {(int32_t)s->frame,y,x,sl->type,mb->type,mb->skipped,
                         mb->pcm ? 0 : 2 + mb->tx8,mb->pcm ? 0 : sl->qp,mb->cbp,mb->chroma};
    output(sl, 'B', v, sizeof(v) / sizeof(v[0]));
    for (int i = 0; i < 16; ++i) {
        const H264Cell *c = &mb->cell[i];
        int list = c->ref[0] >= 0 ? 0 : 1;
        int ref = c->ref[list];
#ifdef TENSIX_VIDEO_RECONSTRUCT
        H264Colocated *col = colocated(sl, (int)s->slot, (unsigned)i, 1);
#else
        H264Colocated *col = &s->dpb[s->slot].block[sl->addr][i];
#endif
        col->identity = 0;
        col->mv = (H264Vector){0,0};
        if (ref >= 0) {
            const H264Reference *r = get_ref(sl, list, ref);
            if (!r)
                return H264_REFERENCE;
            col->identity = (r->id << 1) | (ref == 0);
            col->mv = c->mv[list];
        }
        const int32_t p[] = {(int32_t)s->frame,y,x,i,c->mode,
            c->ref[0],c->mv[0].x,c->mv[0].y,c->ref[1],c->mv[1].x,c->mv[1].y};
        output(sl, 'P', p, sizeof(p) / sizeof(p[0]));
    }
#ifdef TENSIX_VIDEO_RECONSTRUCT
    recon_mb(sl, mb);
#endif
    return s->status;
}

static int macroblock(Slice *sl, int skipped)
{
    int i;
#ifdef TENSIX_VIDEO_RECONSTRUCT
    H264Mb *m = recon_neighbor(sl, sl->addr);
#else
    H264Mb *m = &sl->s->mb[sl->addr];
#endif
    const H264Mb *a = neighbor(sl, -1, 0, 4, &i), *b = neighbor(sl, 0, -1, 4, &i);
    clear(m, sizeof(*m));
    for (i = 0; i < 16; ++i)
        m->cell[i].ref[0] = m->cell[i].ref[1] = m->cell[i].mode = -1;
    m->chroma = -1;
    m->skipped = (int8_t)skipped;
    if (skipped) {
        m->type = -1;
        sl->last_delta = 0;
        int status = skip_prediction(sl, m);
        return status ? status : emit_mb(sl, m);
    }

    m->type = (int8_t)macroblock_type(sl, a, b);
    int type = m->type;
    int intra = type - (sl->type == I_SLICE ? 0 : sl->type == B_SLICE ? 23 : 5);
    int allow_tx8 = 1;
    if (intra >= 0) {
        m->intra = (int8_t)(intra == PCM ? 3 : intra ? 2 : 1);
        if (intra == PCM) {
            sl->last_delta = 0;
            pcm_samples(sl, m);
            return sl->bits.bad ? H264_INVALID : emit_mb(sl, m);
        }
        intra_prediction(sl, m, intra, a, b);
    } else {
        int status = inter_prediction(sl, m, type, &allow_tx8);
        if (status)
            return status;
    }

    if (m->intra == 2)
        m->cbp = (int8_t)(((intra - 1) / 12) * 15 + 16 * (((intra - 1) / 4) % 3));
    else
        m->cbp = (int8_t)cbp(sl, m, a, b);
    if ((m->cbp & 15) && !m->intra && sl->pps->tx8 && allow_tx8)
        m->tx8 = (int8_t)tx8_flag(sl, a, b);

    if (m->cbp || m->intra == 2) {
        sl->last_delta = qp_delta(sl);
        sl->qp = (sl->qp + sl->last_delta + 52) % 52;
        residual(sl, m);
    } else {
        sl->last_delta = 0;
    }
    return sl->bits.bad ? H264_INVALID : emit_mb(sl, m);
}

static int slice_data(Slice *sl)
{
    unsigned total = sl->sps->width * sl->sps->height;
    Bits *b = &sl->bits;
    sl->addr = sl->first;
    if (sl->pps->cabac) {
        while (b->left)
            if (!bit(b))
                b->bad = 1;
        init_arithmetic(sl);
        while (sl->addr < total && !b->bad) {
            int skipped = 0;
            if (sl->type != I_SLICE) {
                int i;
                const H264Mb *a = neighbor(sl, -1, 0, 4, &i);
                const H264Mb *b_mb = neighbor(sl, 0, -1, 4, &i);
                int ctx = (a && !a->skipped) + (b_mb && !b_mb->skipped);
                skipped = (int)decision(sl, (sl->type == B_SLICE ? 24 : 11) + ctx);
            }
            int status = macroblock(sl, skipped);
            if (status)
                return status;
            ++sl->addr;
            if (terminate(sl))
                return b->bad ? H264_INVALID : H264_OK;
        }
        return H264_INVALID;
    }

    do {
        if (sl->type != I_SLICE) {
            unsigned run = ue_max(b, total - sl->addr);
            for (unsigned j = 0; j < run; ++j) {
                int status = macroblock(sl, 1);
                if (status)
                    return status;
                ++sl->addr;
            }
            if (run && !more_rbsp(b))
                break;
        }
        if (sl->addr >= total || b->bad)
            return H264_INVALID;
        int status = macroblock(sl, 0);
        if (status)
            return status;
        ++sl->addr;
    } while (more_rbsp(b));
    trailing(b);
    return b->bad ? H264_INVALID : H264_OK;
}

static int same_picture(const H264Picture *a, const H264Picture *b)
{
    return a->number == b->number && a->pps == b->pps && a->idr == b->idr &&
           a->idr_id == b->idr_id && a->ref == b->ref && a->poc_lsb == b->poc_lsb &&
           a->delta[0] == b->delta[0] && a->delta[1] == b->delta[1] &&
           a->delta_bottom == b->delta_bottom;
}

static int slice_nal(H264State *s, const Bits *bits, unsigned type,
                     unsigned ref, H264Emit emit, void *opaque)
{
#ifdef TENSIX_VIDEO_RECONSTRUCT
    Slice *sl = recon_slice_storage(opaque);
#else
    Slice local_slice;
    Slice *sl = &local_slice;
#endif
    clear(sl, sizeof(*sl));
    sl->s = s;
    sl->emit = emit;
    sl->opaque = opaque;
    sl->bits = *bits;
    unsigned redundant = 0;
    int status = slice_header(sl, type, ref, &redundant);
    if (status || redundant)
        return status;
    if (sl->first >= sl->sps->width * sl->sps->height)
        return H264_INVALID;
    if (!sl->first) {
        if (s->active)
            return H264_UNSUPPORTED;
        status = start_picture(sl);
        if (status)
            return status;
    } else {
        if (!s->active || sl->first != s->next_mb || !same_picture(&sl->pic, &s->pic))
            return H264_UNSUPPORTED;
        copy(&sl->pic, &s->pic, sizeof(sl->pic));
    }
    status = reference_lists(sl);
    if (status)
        return status;
#ifdef TENSIX_VIDEO_RECONSTRUCT
    recon_slice(sl);
    if (s->status)
        return s->status;
#endif
    status = slice_data(sl);
    if (status)
        return status;
    s->next_mb = sl->addr;
    return sl->addr == sl->sps->width * sl->sps->height ? end_picture(sl) : H264_OK;
}

static uint32_t start_code(const uint8_t *buf, uint32_t len, uint32_t at, uint32_t *next)
{
    unsigned zeros = 0;
    for (uint32_t i = at; i < len; ++i) {
        if (buf[i] == 1 && zeros >= 2) {
            *next = i + 1;
            return i - zeros;
        }
        zeros = buf[i] == 0 ? zeros + 1 : 0;
    }
    *next = 0;
    return len - zeros;
}

static int nal(H264State *s, const uint8_t *buf, uint32_t len, H264Emit emit, void *opaque)
{
    if (!len || (buf[0] & 128))
        return H264_INVALID;
    unsigned type = buf[0] & 31u, ref = (buf[0] >> 5) & 3u;
    Bits b = {0};
    b.data = buf + 1;
    b.size = len - 1;
#ifdef TENSIX_VIDEO_RECONSTRUCT
    if (type == 1 || type == 5 || type == 7 || type == 8) {
        uint8_t *syntax = recon_syntax(opaque);
        uint32_t size = 0;
        while (b.next < b.size && !b.bad)
            syntax[size++] = (uint8_t)rbsp_byte(&b);
        if (b.bad)
            return H264_INVALID;
        b.data = syntax;
        b.size = size;
        b.next = 0;
        b.unescaped = 1;
    }
#endif
    if (type == 1 || type == 5)
        return slice_nal(s, &b, type, ref, emit, opaque);
    if (type == 7 || type == 8) {
        if (s->active)
            return H264_UNSUPPORTED;
        return type == 7 ? sps_nal(s, &b) : pps_nal(s, &b);
    }
    if (type == 10 || type == 11) {
        if (s->active)
            return H264_INVALID;
        empty_dpb(s);
        s->prev_ref_num = -1;
        s->prev_num = s->prev_offset = s->prev_ref_lsb = s->prev_ref_msb = 0;
        s->have_picture = 0;
    }
    if ((type >= 2 && type <= 4) || (type >= 13 && type <= 21))
        return H264_UNSUPPORTED;
    return H264_OK;
}

void h264_init(H264State *s)
{
    clear(s, sizeof(*s));
    s->prev_ref_num = -1;
    s->max_long = -1;
}

int h264_parse(H264State *s, const uint8_t *buf, uint32_t len, H264Emit emit, void *opaque)
{
    if (s->status)
        return s->status;
    if (!len || !buf)
        return H264_INVALID;

    uint32_t begin;
    uint32_t leading = start_code(buf, len, 0, &begin);
    if (leading != 0 || !begin || begin >= len)
        return H264_INVALID;

    do {
        uint32_t next;
        uint32_t end = start_code(buf, len, begin, &next);
        s->status = nal(s, buf + begin, end - begin, emit, opaque);
        if (!s->status && next == len)
            s->status = H264_INVALID;
        begin = next;
    } while (!s->status && begin);
    return s->status;
}

int h264_finish(H264State *s)
{
    if (!s->status && s->active)
        s->status = H264_INVALID;
    return s->status;
}
