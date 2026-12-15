// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

typedef struct {
    const uint8_t *next, *end;
    uint32_t cursor, limit;
    const Vp9Input *input;
    unsigned byte, left;
    int failed;
} RawBits;

static int raw_fetch(RawBits *r)
{
    if (r->failed || r->cursor >= r->limit || !r->input)
        return 0;
    const uint8_t *ptr = 0;
    uint32_t avail = r->input->fetch(r->input->user, r->cursor, r->limit, &ptr);
    if (!avail || !ptr) {
        r->failed = 1;
        return 0;
    }
    if (avail > r->limit - r->cursor)
        avail = r->limit - r->cursor;
    r->next = ptr;
    r->end = ptr + avail;
    r->cursor += avail;
    return 1;
}

static unsigned raw(RawBits *r, unsigned count)
{
    unsigned value = 0;
    while (count--) {
        if (r->left == 0) {
            if (r->next == r->end && !raw_fetch(r)) {
                r->failed = 1;
                return 0;
            }
            r->byte = *r->next++;
            r->left = 8;
        }
        value = (value << 1) | ((r->byte >> --r->left) & 1);
    }
    return value;
}

static int raw_signed(RawBits *r, unsigned bits)
{
    int value = (int)raw(r, bits);
    return raw(r, 1) ? -value : value;
}

static unsigned raw_probability(RawBits *r)
{
    return raw(r, 1) ? raw(r, 8) : 255;
}

static void picture_size(RawBits *r, Vp9Picture *p)
{
    p->width = raw(r, 16) + 1;
    p->height = raw(r, 16) + 1;
}

static void render_size(RawBits *r, Vp9Picture *p)
{
    if (raw(r, 1)) {
        p->render_width = raw(r, 16) + 1;
        p->render_height = raw(r, 16) + 1;
    } else {
        p->render_width = p->width;
        p->render_height = p->height;
    }
}

static void reset_past(Vp9 *s)
{
    Vp9Frame *f = &s->frame;
    Vp9Parameters *p = &s->pending_params;
    vp9_zero(p, sizeof(*p));
    p->loop_ref_delta[0] = 1;
    p->loop_ref_delta[2] = -1;
    p->loop_ref_delta[3] = -1;
    vp9_zero(f->sign_bias, sizeof(f->sign_bias));

    if (f->key || f->error_resilient || f->reset_context == 3)
        s->reset_contexts = 15;
    else if (f->reset_context == 2)
        s->reset_contexts = 1u << f->context;
    f->context = 0;
}

static const Vp9Probs *prior_probs(const Vp9 *s)
{
    unsigned context = s->frame.context;
    return s->reset_contexts & (1u << context) ? &vp9_defaults : &s->saved[context];
}

static void loop_filter(RawBits *r, Vp9 *s)
{
    Vp9Frame *f = &s->frame;
    Vp9Parameters *p = &s->pending_params;
    f->loop_level = raw(r, 6);
    f->loop_sharpness = raw(r, 3);
    f->loop_delta_enabled = raw(r, 1);
    if (f->loop_delta_enabled && raw(r, 1)) {
        for (unsigned i = 0; i < 4; ++i)
            if (raw(r, 1))
                p->loop_ref_delta[i] = raw_signed(r, 6);
        for (unsigned i = 0; i < 2; ++i)
            if (raw(r, 1))
                p->loop_mode_delta[i] = raw_signed(r, 6);
    }
}

static void segmentation(RawBits *r, Vp9 *s)
{
    static const uint8_t bits[4] = {8, 6, 2, 0};
    Vp9Frame *f = &s->frame;
    Vp9Parameters *p = &s->pending_params;
    f->seg_enabled = raw(r, 1);
    if (!f->seg_enabled)
        return;
    f->seg_update_map = raw(r, 1);
    if (f->seg_update_map) {
        for (unsigned i = 0; i < 7; ++i)
            f->seg_tree[i] = raw_probability(r);
        f->seg_temporal = raw(r, 1);
        for (unsigned i = 0; i < 3; ++i)
            f->seg_pred[i] = f->seg_temporal ? raw_probability(r) : 255;
    }
    f->seg_update_data = raw(r, 1);
    if (f->seg_update_data) {
        p->seg_absolute = raw(r, 1);
        for (unsigned seg = 0; seg < 8; ++seg) {
            for (unsigned feature = 0; feature < 4; ++feature) {
                unsigned enabled = raw(r, 1);
                int value = 0;
                if (enabled)
                    value = feature < 2 ? raw_signed(r, bits[feature])
                                        : (int)raw(r, bits[feature]);
                p->feature_enabled[seg][feature] = enabled;
                p->feature[seg][feature] = value;
            }
        }
    }
    for (unsigned seg = 0; seg < 8; ++seg)
        for (unsigned feature = 0; feature < 4; ++feature)
            f->segment_features |= p->feature_enabled[seg][feature] << feature;
}

static void tile_info(RawBits *r, Vp9Frame *f)
{
    unsigned sb_cols = (f->mi_cols + 7) >> 3;
    unsigned min_cols = 0, max_cols = 0;
    while ((64u << min_cols) < sb_cols)
        ++min_cols;
    while ((sb_cols >> (max_cols + 1)) >= 4)
        ++max_cols;
    f->tile_cols_log2 = min_cols;
    while (f->tile_cols_log2 < max_cols && raw(r, 1))
        ++f->tile_cols_log2;
    f->tile_rows_log2 = raw(r, 1);
    if (f->tile_rows_log2)
        f->tile_rows_log2 += raw(r, 1);
}

static Vp9Status uncompressed(Vp9 *s, const uint8_t *buf, uint32_t len, int scan)
{
    static const uint8_t filters[4] = {
        VP9_SMOOTH, VP9_REGULAR, VP9_SHARP, VP9_BILINEAR
    };
    RawBits r = {0, 0, 0, len, s->input, 0, 0, 0};
    if (!s->input) {
        r.next = buf;
        r.end = buf + len;
        r.cursor = len;
    }
    Vp9Frame *f = &s->frame;
    Vp9Picture *p = &f->picture;
    if (raw(&r, 2) != 2)
        return VP9_HEADER;
    if (raw(&r, 2) != 0)
        return VP9_PROFILE;
    f->existing = raw(&r, 1);
    if (f->existing) {
        f->existing_slot = raw(&r, 3);
        if (r.failed)
            return VP9_HEADER;
        if (s->refs[f->existing_slot].width == 0)
            return VP9_REFERENCE;
        vp9_copy(p, &s->refs[f->existing_slot], sizeof(*p));
        f->show = 1;
        f->uncompressed_bytes = 1;
        s->header_padding_bits = (uint64_t)(len - 1) * 8;
        for (;;) {
            while (r.next != r.end)
                s->header_nonzero_padding_bits += vp9_ones(*r.next++);
            if (r.cursor >= r.limit)
                break;
            if (!raw_fetch(&r))
                return VP9_HEADER;
        }
        return VP9_OK;
    }

    f->key = !raw(&r, 1);
    f->show = raw(&r, 1);
    f->error_resilient = raw(&r, 1);
    f->intra = f->key;
    if (!f->key) {
        f->intra = f->show ? 0 : raw(&r, 1);
        if (!f->error_resilient)
            f->reset_context = raw(&r, 2);
    }
    if (f->intra) {
        if (raw(&r, 24) != 0x498342)
            return VP9_HEADER;
        if (f->key) {
            p->color_space = raw(&r, 3);
            if (p->color_space == 7)
                return VP9_PROFILE;
            p->full_range = raw(&r, 1);
            f->refresh_refs = 255;
        } else {
            p->color_space = 1; /* BT.601 for profile 0 intra-only frames. */
            f->refresh_refs = raw(&r, 8);
        }
        picture_size(&r, p);
        render_size(&r, p);
    } else {
        f->refresh_refs = raw(&r, 8);
        for (unsigned i = 0; i < 3; ++i) {
            f->ref_slot[i] = raw(&r, 3);
            f->sign_bias[i + 1] = raw(&r, 1);
            if (s->refs[f->ref_slot[i]].width == 0)
                return VP9_REFERENCE;
        }
        p->color_space = s->refs[f->ref_slot[0]].color_space;
        p->full_range = s->refs[f->ref_slot[0]].full_range;
        for (unsigned i = 0; i < 3; ++i) {
            if (raw(&r, 1)) {
                const Vp9Picture *ref = &s->refs[f->ref_slot[i]];
                p->width = ref->width;
                p->height = ref->height;
                break;
            }
        }
        if (!p->width)
            picture_size(&r, p);
        render_size(&r, p);
        f->high_precision_mv = raw(&r, 1);
        f->filter = raw(&r, 1) ? VP9_SWITCHABLE : filters[raw(&r, 2)];
    }

    if (!scan && (p->width > VP9_MAX_WIDTH || p->height > VP9_MAX_HEIGHT ||
                  ((p->width + 63) / 64) * ((p->height + 63) / 64) > VP9_MAX_SB_COUNT))
        return VP9_CAPACITY;
    f->mi_cols = (p->width + 7) >> 3;
    f->mi_rows = (p->height + 7) >> 3;
    int same_size = p->width == s->prev_width && p->height == s->prev_height;
    f->use_prev_mvs = same_size && s->prev_show && !s->prev_intra &&
                      !f->error_resilient && !f->intra;
    s->reset_segment = !same_size || f->intra || f->error_resilient;

    if (!f->error_resilient) {
        f->refresh_context = raw(&r, 1);
        f->parallel = raw(&r, 1);
    } else {
        f->parallel = 1;
    }
    f->context = raw(&r, 2);
    if (f->intra || f->error_resilient)
        reset_past(s);
    if (!((s->contexts_valid | s->reset_contexts) & (1u << f->context)))
        return VP9_REFERENCE;

    loop_filter(&r, s);
    f->base_q = raw(&r, 8);
    f->lossless = f->base_q == 0;
    for (unsigned i = 0; i < 3; ++i) {
        f->delta_q[i] = raw(&r, 1) ? raw_signed(&r, 4) : 0;
        f->lossless &= f->delta_q[i] == 0;
    }
    segmentation(&r, s);
    tile_info(&r, f);
    f->compressed_bytes = raw(&r, 16);
    if (r.failed || f->compressed_bytes == 0)
        return VP9_HEADER;
    s->header_padding_bits = r.left;
    s->header_nonzero_padding_bits = vp9_ones(raw(&r, r.left));
    f->uncompressed_bytes = r.cursor - (uint32_t)(r.end - r.next);
    if (f->compressed_bytes >= len - f->uncompressed_bytes)
        return VP9_HEADER;
    return VP9_OK;
}

static unsigned term_subexp(Vp9Bool *b)
{
    if (!vp9_read_bool(b, 128))
        return vp9_read_literal(b, 4);
    if (!vp9_read_bool(b, 128))
        return 16 + vp9_read_literal(b, 4);
    if (!vp9_read_bool(b, 128))
        return 32 + vp9_read_literal(b, 5);
    unsigned v = vp9_read_literal(b, 7);
    return v < 65 ? v + 64 : 2 * v - 1 + vp9_read_bool(b, 128);
}

static unsigned recenter(unsigned delta, unsigned mid)
{
    if (delta > 2 * mid)
        return delta;
    if (delta & 1)
        return mid - ((delta + 1) >> 1);
    return mid + (delta >> 1);
}

static void diff_updates(Vp9Bool *b, void *dst, unsigned count)
{
    uint8_t *p = dst;
    for (unsigned i = 0; i < count; ++i) {
        if (vp9_read_bool(b, 252)) {
            unsigned delta = vp9_inv_map[term_subexp(b)];
            unsigned mid = p[i] - 1u;
            p[i] = mid <= 127 ? 1 + recenter(delta, mid)
                              : 255 - recenter(delta, 254 - mid);
        }
    }
}

static void mv_updates(Vp9Bool *b, void *dst, unsigned count)
{
    uint8_t *p = dst;
    for (unsigned i = 0; i < count; ++i)
        if (vp9_read_bool(b, 252))
            p[i] = (vp9_read_literal(b, 7) << 1) | 1;
}

static void compressed(Vp9 *s, Vp9Bool *b)
{
    Vp9Frame *f = &s->frame;
    Vp9Probs *p = &s->probs;
    if (!f->lossless) {
        f->tx_mode = vp9_read_literal(b, 2);
        if (f->tx_mode == 3)
            f->tx_mode += vp9_read_bool(b, 128);
    }
    if (f->tx_mode == VP9_TX_SELECT) {
        for (unsigned tx = 1; tx <= 3; ++tx)
            for (unsigned ctx = 0; ctx < 2; ++ctx)
                diff_updates(b, p->tx[tx][ctx], tx);
    }
    for (unsigned tx = 0; tx <= vp9_min(f->tx_mode, 3); ++tx) {
        if (vp9_read_bool(b, 128)) {
            for (unsigned plane = 0; plane < 2; ++plane)
                for (unsigned inter = 0; inter < 2; ++inter)
                    for (unsigned band = 0; band < 6; ++band)
                        diff_updates(b, p->coef[tx][plane][inter][band], band ? 18 : 9);
        }
    }
    diff_updates(b, p->skip, sizeof(p->skip));
    if (f->intra)
        return;

    diff_updates(b, p->inter_mode, sizeof(p->inter_mode));
    if (f->filter == VP9_SWITCHABLE)
        diff_updates(b, p->filter, sizeof(p->filter));
    diff_updates(b, p->is_inter, sizeof(p->is_inter));
    if ((f->sign_bias[VP9_LAST] != f->sign_bias[VP9_GOLDEN] ||
         f->sign_bias[VP9_LAST] != f->sign_bias[VP9_ALTREF]) &&
         vp9_read_bool(b, 128)) {
        f->reference_mode = VP9_COMPOUND + vp9_read_bool(b, 128);
        if (f->sign_bias[VP9_LAST] == f->sign_bias[VP9_GOLDEN]) {
            f->fixed_ref = VP9_ALTREF;
            f->variable_ref[0] = VP9_LAST;
            f->variable_ref[1] = VP9_GOLDEN;
        } else if (f->sign_bias[VP9_LAST] == f->sign_bias[VP9_ALTREF]) {
            f->fixed_ref = VP9_GOLDEN;
            f->variable_ref[0] = VP9_LAST;
            f->variable_ref[1] = VP9_ALTREF;
        } else {
            f->fixed_ref = VP9_LAST;
            f->variable_ref[0] = VP9_GOLDEN;
            f->variable_ref[1] = VP9_ALTREF;
        }
    }
    if (f->reference_mode == VP9_REFERENCE_SELECT)
        diff_updates(b, p->comp_mode, sizeof(p->comp_mode));
    if (f->reference_mode != VP9_COMPOUND)
        diff_updates(b, p->single_ref, sizeof(p->single_ref));
    if (f->reference_mode != VP9_SINGLE)
        diff_updates(b, p->comp_ref, sizeof(p->comp_ref));
    diff_updates(b, p->y_mode, sizeof(p->y_mode));
    diff_updates(b, p->partition, sizeof(p->partition));

    mv_updates(b, p->mv_joint, sizeof(p->mv_joint));
    for (unsigned i = 0; i < 2; ++i) {
        mv_updates(b, &p->mv_sign[i], 1);
        mv_updates(b, p->mv_class[i], sizeof(p->mv_class[i]));
        mv_updates(b, &p->mv_class0[i], 1);
        mv_updates(b, p->mv_bits[i], sizeof(p->mv_bits[i]));
    }
    for (unsigned i = 0; i < 2; ++i) {
        mv_updates(b, p->mv_class0_fr[i], sizeof(p->mv_class0_fr[i]));
        mv_updates(b, p->mv_fr[i], sizeof(p->mv_fr[i]));
    }
    if (f->high_precision_mv) {
        for (unsigned i = 0; i < 2; ++i) {
            mv_updates(b, &p->mv_class0_hp[i], 1);
            mv_updates(b, &p->mv_hp[i], 1);
        }
    }
}

static unsigned tile_edge(unsigned index, unsigned mi, unsigned log2_count)
{
    unsigned sb = (mi + 7) >> 3;
    return vp9_min(((index * sb) >> log2_count) << 3, mi);
}

static int read_be32(const Vp9 *s, const uint8_t *buf, uint32_t pos, uint32_t *out)
{
    uint8_t bytes[4];
    if (!s->input) {
        for (unsigned i = 0; i < 4; ++i)
            bytes[i] = buf[pos + i];
    } else {
        unsigned done = 0;
        while (done < 4) {
            const uint8_t *ptr = 0;
            uint32_t avail = s->input->fetch(s->input->user, pos + done, pos + 4, &ptr);
            if (!avail || !ptr)
                return 0;
            unsigned take = vp9_min(avail, 4 - done);
            for (unsigned i = 0; i < take; ++i)
                bytes[done + i] = ptr[i];
            done += take;
        }
    }
    *out = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
           ((uint32_t)bytes[2] << 8) | bytes[3];
    return 1;
}

static Vp9Status tiles(Vp9 *s, const uint8_t *buf, uint32_t pos, uint32_t left)
{
    const Vp9Frame *f = &s->frame;
    unsigned cols = 1u << f->tile_cols_log2;
    unsigned rows = 1u << f->tile_rows_log2;
    if (cols > VP9_MAX_TILE_COLS)
        return VP9_CAPACITY;
    s->tile_count = cols * rows;
    for (unsigned i = 0; i < s->tile_count; ++i) {
        uint32_t size = left;
        if (i + 1 != s->tile_count) {
            if (left < 4)
                return VP9_TILE_SIZE;
            if (!read_be32(s, buf, pos, &size))
                return VP9_TILE_SIZE;
            pos += 4;
            left -= 4;
        }
        if (!size || size > left)
            return VP9_TILE_SIZE;
        Vp9Tile *t = &s->tiles[i];
        vp9_zero(t, sizeof(*t));
        t->buf = s->input ? 0 : buf + pos;
        t->offset = pos;
        t->size = size;
        t->status = VP9_PENDING;
        unsigned row = i >> f->tile_cols_log2;
        unsigned col = i & (cols - 1);
        t->row_start = tile_edge(row, f->mi_rows, f->tile_rows_log2);
        t->row_end = tile_edge(row + 1, f->mi_rows, f->tile_rows_log2);
        t->col_start = tile_edge(col, f->mi_cols, f->tile_cols_log2);
        t->col_end = tile_edge(col + 1, f->mi_cols, f->tile_cols_log2);
        if (t->col_end - t->col_start > VP9_PAD_COLS)
            return VP9_CAPACITY;
        left -= size;
        pos += size;
    }
    vp9_zero(&s->counts, sizeof(s->counts));
    vp9_zero(s->above_partition, sizeof(s->above_partition));
    vp9_zero(s->above_seg, sizeof(s->above_seg));
    vp9_zero(s->above_nonzero, sizeof(s->above_nonzero));
    return VP9_OK;
}

void vp9_init(Vp9 *s)
{
    s->active = 0;
    s->contexts_valid = 0;
    s->prev_width = 0;
    s->prev_height = 0;
    s->prev_key = 0;
    s->prev_intra = 0;
    s->prev_show = 0;
    s->motion_bank = 0;
    s->seg_bank = 0;
    s->seg_cleared = 1;
    s->input = 0;
    s->motion_io = 0;
    vp9_zero(&s->params, sizeof(s->params));
    vp9_zero(s->refs, sizeof(s->refs));
}

static Vp9Status tile_status(const Vp9 *s)
{
    Vp9Status status = VP9_OK;
    for (unsigned i = 0; i < s->tile_count; ++i) {
        if (s->tiles[i].status == VP9_PENDING)
            status = VP9_PENDING;
        else if (s->tiles[i].status != VP9_OK)
            return s->tiles[i].status;
    }
    return status;
}

static Vp9Status begin_frame(Vp9 *s, const uint8_t *buf, uint32_t len,
                             Vp9Emit emit, void *user, int scan)
{
    if (s->active) {
        Vp9Status status = tile_status(s);
        if (status == VP9_OK || status == VP9_PENDING)
            return VP9_ORDER;
        s->active = 0;
    }
    s->tile_count = 0;
    s->header_bools = 0;
    s->header_padding_bits = 0;
    s->header_nonzero_padding_bits = 0;
    s->reset_contexts = 0;
    vp9_copy(&s->pending_params, &s->params, sizeof(s->params));
    vp9_zero(&s->frame, sizeof(s->frame));
    if ((!buf && !s->input) || !len || len > INT32_MAX)
        return VP9_HEADER;
    Vp9Status status = uncompressed(s, buf, len, scan);
    if (status != VP9_OK)
        return status;
    if (!s->frame.existing) {
        Vp9Bool b;
        uint32_t offset = s->frame.uncompressed_bytes;
        uint32_t size = s->frame.compressed_bytes;
        status = s->input ? vp9_bool_init_stream(&b, s->input, offset, size)
                          : vp9_bool_init(&b, buf + offset, size);
        if (status != VP9_OK)
            return status;
        vp9_copy(&s->probs, prior_probs(s), sizeof(s->probs));
        compressed(s, &b);
        s->header_bools = b.calls;
        uint64_t padding;
        status = vp9_bool_exit(&b, &padding);
        if (status != VP9_OK)
            return status;
        s->header_padding_bits += padding;
        s->header_nonzero_padding_bits += b.nonzero_padding_bits;
        if (!scan) {
            status = tiles(s, buf, offset + size, len - offset - size);
            if (status != VP9_OK)
                return status;
        }
    }
    s->active = 1;
    if (emit)
        emit(user, VP9_EVENT_FRAME, &s->frame);
    return VP9_OK;
}

Vp9Status vp9_begin_frame(Vp9 *s, const uint8_t *buf, uint32_t len,
                          Vp9Emit emit, void *user)
{
    return begin_frame(s, buf, len, emit, user, 0);
}

/* Rounded 8-bit probability. The second path handles large count buckets
 * without multiplying a large count by 256. */
static unsigned empirical_prob(uint32_t zero, uint32_t total)
{
    uint32_t probability;
    if (zero <= (UINT32_MAX - (total >> 1)) >> 8) {
        probability = ((zero << 8) + (total >> 1)) / total;
    } else if (zero == total) {
        probability = 256;
    } else {
        uint32_t remainder = zero;
        probability = 0;
        for (unsigned bit = 0; bit < 8; ++bit) {
            remainder <<= 1;
            probability <<= 1;
            if (remainder >= total) {
                remainder -= total;
                ++probability;
            }
        }
        probability += remainder >= total - remainder;
    }
    return probability ? vp9_min(probability, 255) : 1;
}

static void adapt(Vp9 *s)
{
    Vp9Frame *f = &s->frame;
    uint8_t *out = (uint8_t *)&s->probs;
    const uint8_t *pre = (const uint8_t *)prior_probs(s);
    unsigned limit = f->intra ? sizeof(s->probs.coef) : sizeof(s->probs);
    unsigned coef_factor = (!f->intra && s->prev_key) ? 128 : 112;
    for (unsigned i = 0; i < limit; ++i) {
        uint32_t zero = s->counts.branch[i][0];
        uint32_t one = s->counts.branch[i][1];
        unsigned sat = i < sizeof(s->probs.coef) ? 24 : 20;
        unsigned max_factor = i < sizeof(s->probs.coef) ? coef_factor : 128;
        uint32_t total = zero + one;
        unsigned weight = max_factor * vp9_min(total, sat) / sat;
        unsigned observed = total ? empirical_prob(zero, total) : 128;
        out[i] = (pre[i] * (256 - weight) + observed * weight + 128) >> 8;
    }
}

static void finish_frame(Vp9 *s, int scanned)
{
    const Vp9Frame *f = &s->frame;
    if (!f->existing) {
        if (!scanned && !f->parallel && !f->error_resilient)
            adapt(s);
        for (unsigned i = 0; i < 4; ++i)
            if (s->reset_contexts & (1u << i))
                vp9_copy(&s->saved[i], &vp9_defaults, sizeof(s->probs));
        s->contexts_valid |= s->reset_contexts;
        if (f->refresh_context)
            vp9_copy(&s->saved[f->context], &s->probs, sizeof(s->probs));
        for (unsigned i = 0; i < 8; ++i)
            if (f->refresh_refs & (1u << i))
                vp9_copy(&s->refs[i], &f->picture, sizeof(f->picture));

        vp9_copy(&s->params, &s->pending_params, sizeof(s->params));
        if (!scanned) {
            if (f->seg_update_map) {
                s->seg_bank ^= 1;
                s->seg_cleared = 0;
            } else if (s->reset_segment) {
                s->seg_cleared = 1;
            }
            s->motion_bank ^= 1;
        }
        s->prev_width = f->picture.width;
        s->prev_height = f->picture.height;
        s->prev_key = f->key;
        s->prev_intra = f->intra;
        s->prev_show = f->show;
    }
    s->active = 0;
}

Vp9Status vp9_end_frame(Vp9 *s)
{
    if (!s->active)
        return VP9_ORDER;
    Vp9Status status = tile_status(s);
    if (status == VP9_OK)
        finish_frame(s, 0);
    else if (status != VP9_PENDING)
        s->active = 0;
    return status;
}

#ifndef VP9_RECORD_KERNEL
Vp9Status vp9_parse_frame(Vp9 *s, const uint8_t *buf, uint32_t len,
                          Vp9Emit emit, void *user)
{
    Vp9Status status = vp9_begin_frame(s, buf, len, emit, user);
    if (status != VP9_OK)
        return status;
    unsigned cols = 1u << s->frame.tile_cols_log2;
    unsigned rows = cols ? s->tile_count / cols : 0;
    for (unsigned c = 0; c < cols && status == VP9_OK; ++c) {
        for (unsigned r = 0; r < rows; ++r) {
            status = vp9_decode_tile(s, r * cols + c, emit, user);
            if (status != VP9_OK)
                break;
        }
    }
    return vp9_end_frame(s);
}

static Vp9Status parse_packet(Vp9 *s, const uint8_t *buf, uint32_t len,
                              Vp9Emit emit, void *user, int scan)
{
    s->packet_padding_bytes = 0;
    s->packet_nonzero_padding_bits = 0;
    if (!buf || !len || len > INT32_MAX)
        return VP9_HEADER;

    uint32_t sizes[VP9_MAX_SUBFRAMES] = {len};
    unsigned frames = 1;
    unsigned marker = buf[len - 1];
    if ((marker & 0xe0) == 0xc0) {
        unsigned count = (marker & 7) + 1;
        unsigned magnitude = ((marker >> 3) & 3) + 1;
        unsigned index_size = 2 + count * magnitude;
        if (index_size <= len && buf[len - index_size] == marker) {
            frames = count;
            uint32_t left = len - index_size;
            const uint8_t *index = buf + left + 1;
            for (unsigned i = 0; i < frames; ++i) {
                uint32_t size = 0;
                for (unsigned j = 0; j < magnitude; ++j)
                    size |= (uint32_t)*index++ << (8 * j);
                if (!size || size > left)
                    return VP9_SUPERFRAME;
                sizes[i] = size;
                left -= size;
            }
            s->packet_padding_bytes = left;
            const uint8_t *end = buf + len - index_size;
            for (const uint8_t *p = end - left; p != end; ++p)
                s->packet_nonzero_padding_bits += vp9_ones(*p);
        }
    }

    Vp9Status first_error = VP9_OK;
    for (unsigned i = 0; i < frames; ++i) {
        Vp9Status status;
        if (scan) {
            status = begin_frame(s, buf, sizes[i], emit, user, 1);
            if (status == VP9_OK)
                finish_frame(s, 1);
        } else {
            status = vp9_parse_frame(s, buf, sizes[i], emit, user);
        }
        if (first_error == VP9_OK)
            first_error = status;
        if (emit) {
            Vp9FrameDone done = {i, sizes[i], status};
            emit(user, VP9_EVENT_FRAME_DONE, &done);
        }
        buf += sizes[i];
    }
    return first_error;
}

Vp9Status vp9_parse_packet(Vp9 *s, const uint8_t *buf, uint32_t len,
                           Vp9Emit emit, void *user)
{
    return parse_packet(s, buf, len, emit, user, 0);
}

Vp9Status vp9_scan_packet(Vp9 *s, const uint8_t *buf, uint32_t len,
                          Vp9Emit emit, void *user)
{
    return parse_packet(s, buf, len, emit, user, 1);
}
#endif
