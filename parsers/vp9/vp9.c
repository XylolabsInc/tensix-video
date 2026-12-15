// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "vp9.h"

#include <stddef.h>

#include "tables.inc"

enum { B4X4, B4X8, B8X4, B8X8, B8X16, B16X8, B16X16, B16X32,
       B32X16, B32X32, B32X64, B64X32, B64X64 };
enum { NONE = -1, INTRA, LAST, GOLDEN, ALT };
enum { NEAREST = 10, NEAR, ZERO, NEW };
enum { SINGLE, COMPOUND, SELECT_REFERENCE };
enum { REGULAR, SMOOTH, SHARP, BILINEAR, SWITCHABLE };
enum { ALT_Q, ALT_LF, FORCE_REF, FORCE_SKIP };

/* VP9 v0.7, sections 6.4.10, 6.5, 9.3.1 and 10.2. */
static const uint8_t log_w[] = {0,0,1,1,1,2,2,2,3,3,3,4,4};
static const uint8_t log_h[] = {0,1,0,1,2,1,2,3,2,3,4,3,4};
static const uint8_t size_group[] = {0,0,0,1,1,1,2,2,2,3,3,3,3};
static const uint8_t max_tx[] = {0,0,0,1,1,1,2,2,2,3,3,3,3};
static const uint8_t subsize[4][4] = {
    { B8X8, B16X16, B32X32, B64X64 }, { B8X4, B16X8, B32X16, B64X32 },
    { B4X8, B8X16, B16X32, B32X64 }, { B4X4, B8X8, B16X16, B32X32 }
};
static const int8_t intra_tree[] = {
    0,2,-9,4,-1,6,8,12,-2,10,-4,-5,-3,14,-8,16,-6,-7
};
static const int8_t part_tree[] = {0,2,-1,4,-2,-3};
static const int8_t seg_tree[] = {2,4,6,8,10,12,0,-1,-2,-3,-4,-5,-6,-7};
static const int8_t inter_tree[] = {-2,2,0,4,-1,-3};
static const int8_t filter_tree[] = {0,2,-1,-2};
static const int8_t tx_tree[4][6] = {{0}, {0,-1}, {0,2,-1,-2}, {0,2,-1,4,-2,-3}};
static const int8_t joint_tree[] = {0,2,-1,4,-2,-3};
static const int8_t mv_class_tree[] = {
    0,2,-1,4,6,8,-2,-3,10,12,-4,-5,-6,14,16,18,-7,-8,-9,-10
};
static const int8_t token_tree[] = {
    0,2,-1,4,6,10,-2,8,-3,-4,12,14,-5,-6,16,18,-7,-8,-9,-10
};

typedef struct {
    const uint8_t *buf;
    uint32_t len, byte;
    unsigned bit, range, value;
    int bad;
} Reader;

typedef struct {
    Vp9State *s;
    Vp9Emit emit;
    void *opaque;
    Reader bools;
    int rows, cols, tile_left, tile_right;
    int tile_cols, tile_rows;
    int key, intra, show, resilient, parallel, refresh, slot, reset;
    int use_previous, reset_segments, update_map, temporal, segmented, lossless;
    int ref_index[4], bias[4], ref_mode, fixed, variable[2];
    int high_precision, filter, tx_mode, q, refresh_mask;
} Frame;

#ifdef TENSIX_VIDEO_RECONSTRUCT
static void recon_header(Frame *f, int existing);
static void recon_tile(Frame *f, unsigned ordinal, int top, int bottom, int finish);
static void recon_superblock(Frame *f, int finish);
static void recon_block(Frame *f, const Vp9Mi *b, int y, int x, int coded_skip, int quant);
#endif

static int min_int(int a, int b) { return a < b ? a : b; }
static int max_int(int a, int b) { return a > b ? a : b; }
static int clip(int x, int lo, int hi) { return min_int(max_int(x, lo), hi); }

static void zero_bytes(void *dst, size_t len)
{
    volatile uint8_t *out = (uint8_t *)dst;
    while (len--)
        *out++ = 0;
}

static void copy_bytes(void *dst, const void *src, size_t len)
{
    volatile uint8_t *out = (uint8_t *)dst;
    const uint8_t *in = (const uint8_t *)src;
    while (len--)
        *out++ = *in++;
}

static void output(Frame *f, char type, const int32_t *values, uint32_t count)
{
    if (!f->s->status && !f->bools.bad && f->emit &&
        f->emit(f->opaque, type, values, count))
        f->s->status = VP9_STOPPED;
}

static unsigned raw(Reader *r, unsigned n)
{
    unsigned v = 0;
    while (n--) {
        if (r->byte >= r->len) {
            r->bad = 1;
            return 0;
        }
        v = (v << 1) | ((r->buf[r->byte] >> (7 - r->bit)) & 1u);
        if (++r->bit == 8) {
            r->bit = 0;
            ++r->byte;
        }
    }
    return v;
}

/* VP9 v0.7, section 9.2. */
static unsigned boolean(Reader *r, unsigned probability)
{
    unsigned split = 1 + (((r->range - 1) * probability) >> 8);
    unsigned bit = r->value >= split;
    if (bit) {
        r->range -= split;
        r->value -= split;
    } else {
        r->range = split;
    }
    while (r->range < 128) {
        r->range <<= 1;
        r->value = (r->value << 1) | raw(r, 1);
    }
    return bit;
}

static void start_bool(Reader *r, const uint8_t *buf, uint32_t len)
{
    r->buf = buf;
    r->len = len;
    r->byte = r->bit = 0;
    r->bad = 0;
    r->range = 255;
    r->value = raw(r, 8);
    if (boolean(r, 128))
        r->bad = 1;
}

static unsigned literal(Reader *r, unsigned n)
{
    unsigned v = 0;
    while (n--)
        v = (v << 1) | boolean(r, 128);
    return v;
}

static int signed_raw(Reader *r, unsigned n)
{
    int magnitude = (int)raw(r, n);
    return raw(r, 1) ? -magnitude : magnitude;
}

static void count_bin(Frame *f, const uint8_t *p, unsigned bin)
{
    size_t i = (size_t)((uintptr_t)p - (uintptr_t)&f->s->probs);
    if (!f->parallel)
        ++f->s->counts[i][bin];
}

static unsigned bin(Frame *f, const uint8_t *p)
{
    unsigned b = boolean(&f->bools, *p);
    count_bin(f, p, b);
    return b;
}

static int tree(Frame *f, const int8_t *nodes, const uint8_t *p, int counted)
{
    int node = 0;
    do {
        const uint8_t *prob = p + (node >> 1);
        unsigned b = counted ? bin(f, prob) : boolean(&f->bools, *prob);
        node = nodes[node + b];
    } while (node > 0);
    return -node;
}

static void defaults(Vp9Probs *p)
{
#define DEFAULT(member, table) copy_bytes(&p->member, default_##table, sizeof(p->member))
    copy_bytes(&p->coef, VIDEO_L1_TABLE(default_coef_probs), sizeof(p->coef));
    DEFAULT(part, partition_probs);
    DEFAULT(y, y_mode_probs);
    DEFAULT(uv, uv_mode_probs);
    DEFAULT(skip, skip_prob);
    DEFAULT(inter, is_inter_prob);
    DEFAULT(compound, comp_mode_prob);
    DEFAULT(comp_ref, comp_ref_prob);
    DEFAULT(single, single_ref_prob);
    DEFAULT(tx, tx_probs);
    DEFAULT(inter_mode, inter_mode_probs);
    DEFAULT(filter, interp_filter_probs);
    DEFAULT(joint, mv_joint_probs);
    DEFAULT(sign, mv_sign_prob);
    DEFAULT(mv_class, mv_class_probs);
    DEFAULT(class0, mv_class0_bit_prob);
    DEFAULT(bits, mv_bits_prob);
    DEFAULT(class0_fr, mv_class0_fr_probs);
    DEFAULT(fr, mv_fr_probs);
    DEFAULT(class0_hp, mv_class0_hp_prob);
    DEFAULT(hp, mv_hp_prob);
#undef DEFAULT
}

void vp9_init(Vp9State *s)
{
    zero_bytes(s, sizeof(*s));
    defaults(&s->probs);
    for (int i = 0; i < 4; ++i)
        copy_bytes(&s->context[i], &s->probs, sizeof(s->probs));
}

static void independence(Frame *f)
{
    Vp9State *s = f->s;
    zero_bytes(s->feature_on, sizeof(s->feature_on));
    zero_bytes(s->feature, sizeof(s->feature));
    s->seg_absolute = 0;
    s->lf_delta_enabled = 1;
    s->lf_ref[0] = 1;
    s->lf_ref[1] = 0;
    s->lf_ref[2] = s->lf_ref[3] = -1;
    s->lf_mode[0] = s->lf_mode[1] = 0;
    defaults(&s->probs);
    if (f->key || f->resilient || f->reset == 3) {
        for (int i = 0; i < 4; ++i)
            copy_bytes(&s->context[i], &s->probs, sizeof(s->probs));
    } else if (f->reset == 2) {
        copy_bytes(&s->context[f->slot], &s->probs, sizeof(s->probs));
    }
    f->slot = 0;
}

static unsigned seg_probability(Reader *r)
{
    return raw(r, 1) ? raw(r, 8) : 255;
}

static void filter_quant_segments(Frame *f, Reader *r)
{
    static const unsigned seg_width[] = {8,6,2,0}; /* VP9 v0.7, 6.2.11. */
    Vp9State *s = f->s;
    s->lf_level = (uint8_t)raw(r, 6);
    s->lf_sharpness = (uint8_t)raw(r, 3);
    s->lf_delta_enabled = (uint8_t)raw(r, 1);
    if (s->lf_delta_enabled && raw(r, 1)) {
        for (int i = 0; i < 4; ++i)
            if (raw(r, 1))
                s->lf_ref[i] = (int8_t)signed_raw(r, 6);
        for (int i = 0; i < 2; ++i)
            if (raw(r, 1))
                s->lf_mode[i] = (int8_t)signed_raw(r, 6);
    }

    f->q = (int)raw(r, 8);
    f->lossless = f->q == 0;
    for (int i = 0; i < 3; ++i) {
        s->delta_q[i] = raw(r, 1) ? (int8_t)signed_raw(r, 4) : 0;
        f->lossless &= s->delta_q[i] == 0;
    }

    f->segmented = (int)raw(r, 1);
    if (!f->segmented)
        return;
    f->update_map = (int)raw(r, 1);
    if (f->update_map) {
        for (int i = 0; i < 7; ++i)
            s->seg_probs[i] = (uint8_t)seg_probability(r);
        f->temporal = (int)raw(r, 1);
        for (int i = 0; i < 3; ++i)
            s->seg_pred[i] = f->temporal ? (uint8_t)seg_probability(r) : 255;
    }
    if (raw(r, 1)) {
        s->seg_absolute = (uint8_t)raw(r, 1);
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) {
                int v = 0;
                s->feature_on[i][j] = (uint8_t)raw(r, 1);
                if (s->feature_on[i][j])
                    v = j < 2 ? signed_raw(r, seg_width[j]) : (int)raw(r, seg_width[j]);
                s->feature[i][j] = v;
            }
    }
}

static void image_size(Reader *r, Vp9Size *size)
{
    size->width = raw(r, 16) + 1;
    size->height = raw(r, 16) + 1;
}

static void render_size(Reader *r, Vp9Size *size)
{
    size->render_width = size->width;
    size->render_height = size->height;
    if (raw(r, 1)) {
        size->render_width = raw(r, 16) + 1;
        size->render_height = raw(r, 16) + 1;
    }
}

static int uncompressed_header(Frame *f, Reader *r, unsigned *compressed,
                               int *existing)
{
    Vp9State *s = f->s;
    unsigned marker = raw(r, 2);
    unsigned profile = raw(r, 1);
    profile |= raw(r, 1) << 1;
    if (r->bad || marker != 2)
        return VP9_INVALID;
    if (profile)
        return VP9_UNSUPPORTED;
    if (raw(r, 1)) {
        *existing = (int)raw(r, 3);
        if (!s->reference[*existing].width)
            return VP9_REFERENCE;
        return VP9_OK;
    }
    f->key = !raw(r, 1);
    f->show = (int)raw(r, 1);
    f->resilient = (int)raw(r, 1);
    f->intra = f->key;
    if (!f->key) {
        f->intra = !f->show && raw(r, 1);
        f->reset = f->resilient ? 0 : (int)raw(r, 2);
    }

    if (f->intra) {
        if (raw(r, 24) != 0x498342)
            return VP9_INVALID;
        s->color_space = f->key ? (uint8_t)raw(r, 3) : 1;
        if (s->color_space == 7)
            return VP9_INVALID;
        s->color_range = f->key ? (uint8_t)raw(r, 1) : 0;
        f->refresh_mask = f->key ? 255 : (int)raw(r, 8);
        image_size(r, &s->size);
    } else {
        static const int filters[] = {SMOOTH, REGULAR, SHARP, BILINEAR};
        int found = 0;
        f->refresh_mask = (int)raw(r, 8);
        for (int i = LAST; i <= ALT; ++i) {
            f->ref_index[i] = (int)raw(r, 3);
            f->bias[i] = (int)raw(r, 1);
            if (!s->reference[f->ref_index[i]].width)
                return VP9_REFERENCE;
        }
        for (int i = LAST; i <= ALT; ++i)
            if (raw(r, 1)) {
                const Vp9Size *ref = &s->reference[f->ref_index[i]];
                s->size.width = ref->width;
                s->size.height = ref->height;
                found = 1;
                break;
            }
        if (!found)
            image_size(r, &s->size);
        render_size(r, &s->size);
        f->high_precision = (int)raw(r, 1);
        f->filter = raw(r, 1) ? SWITCHABLE : filters[raw(r, 2)];
    }
    if (f->intra)
        render_size(r, &s->size);
    if (!f->resilient) {
        f->refresh = (int)raw(r, 1);
        f->parallel = (int)raw(r, 1);
    } else {
        f->parallel = 1;
    }
    f->slot = (int)raw(r, 2);
    if (f->intra || f->resilient)
        independence(f);

    filter_quant_segments(f, r);
    unsigned sb_cols = (s->size.width + 63) >> 6;
    int max_log = 0;
    while ((64u << f->tile_cols) < sb_cols)
        ++f->tile_cols;
    while ((sb_cols >> (max_log + 1)) >= 4)
        ++max_log;
    while (f->tile_cols < max_log && raw(r, 1))
        ++f->tile_cols;
    f->tile_rows = (int)raw(r, 1);
    if (f->tile_rows)
        f->tile_rows += (int)raw(r, 1);
    *compressed = raw(r, 16);
    while (r->bit && !r->bad)
        if (raw(r, 1))
            r->bad = 1;
    if (r->bad || !*compressed || *compressed >= r->len - r->byte || f->tile_cols > 6)
        return VP9_INVALID;
    if (s->size.width > VP9_MAX_WIDTH || s->size.height > VP9_MAX_HEIGHT)
        return VP9_LIMIT;

    f->cols = (int)((s->size.width + 7) >> 3);
    f->rows = (int)((s->size.height + 7) >> 3);
    int same_size = s->previous.width == s->size.width && s->previous.height == s->size.height;
    f->reset_segments = !same_size || f->intra || f->resilient;
    f->use_previous = same_size && s->previous_show && !f->resilient && !f->intra;
    return VP9_OK;
}

/* VP9 v0.7, sections 6.3.3 through 6.3.6. The first 20 entries of
 * inv_map_table are an arithmetic sequence, followed by the other
 * integers in order and a duplicate final entry. */
static unsigned inverse_map(unsigned code)
{
    if (code < 20)
        return 7 + 13 * code;
    unsigned v = code - 19;
    if (v >= 7)
        v += (v - 7) / 12 + 1;
    return v < 254 ? v : 253;
}

static int recenter(int v, int midpoint)
{
    if (v > 2 * midpoint)
        return v;
    return (v & 1) ? midpoint - (v + 1) / 2 : midpoint + v / 2;
}

static void update(Frame *f, void *dst, size_t n, int mv)
{
    uint8_t *p = (uint8_t *)dst;
    Reader *r = &f->bools;
    while (n--) {
        if (boolean(r, 252)) {
            if (mv) {
                *p = (uint8_t)((literal(r, 7) << 1) | 1);
            } else {
                unsigned code;
                if (!literal(r, 1))
                    code = literal(r, 4);
                else if (!literal(r, 1))
                    code = 16 + literal(r, 4);
                else if (!literal(r, 1))
                    code = 32 + literal(r, 5);
                else {
                    unsigned v = literal(r, 7);
                    code = v < 65 ? v + 64 : 2 * v - 1 + literal(r, 1);
                }
                int old = *p - 1;
                int delta = (int)inverse_map(code);
                *p = (uint8_t)(old <= 127 ? 1 + recenter(delta, old)
                                         : 255 - recenter(delta, 254 - old));
            }
        }
        ++p;
    }
}

static void compressed_header(Frame *f)
{
    Vp9Probs *p = &f->s->probs;
    Reader *r = &f->bools;
    f->tx_mode = f->lossless ? 0 : (int)literal(r, 2);
    if (f->tx_mode == 3)
        f->tx_mode += (int)literal(r, 1);
    if (f->tx_mode == 4)
        for (int t = 1; t <= 3; ++t)
            for (int c = 0; c < 2; ++c)
                update(f, p->tx[t][c], (size_t)t, 0);

    for (int t = 0; t <= min_int(3, f->tx_mode); ++t) {
        if (!literal(r, 1))
            continue;
        for (int plane = 0; plane < 2; ++plane)
            for (int inter = 0; inter < 2; ++inter)
                for (int band = 0; band < 6; ++band)
                    update(f, p->coef[t][plane][inter][band], band ? 18 : 9, 0);
    }
    update(f, p->skip, sizeof(p->skip), 0);
    if (f->intra)
        return;

    update(f, p->inter_mode, sizeof(p->inter_mode), 0);
    if (f->filter == SWITCHABLE)
        update(f, p->filter, sizeof(p->filter), 0);
    update(f, p->inter, sizeof(p->inter), 0);
    if ((f->bias[LAST] != f->bias[GOLDEN] || f->bias[LAST] != f->bias[ALT]) &&
        literal(r, 1)) {
        f->ref_mode = COMPOUND + (int)literal(r, 1);
        if (f->bias[LAST] == f->bias[GOLDEN])
            f->fixed = ALT;
        else if (f->bias[LAST] == f->bias[ALT])
            f->fixed = GOLDEN;
        else
            f->fixed = LAST;
        f->variable[0] = f->fixed == LAST ? GOLDEN : LAST;
        f->variable[1] = f->fixed == ALT ? GOLDEN : ALT;
    }
    if (f->ref_mode == SELECT_REFERENCE)
        update(f, p->compound, sizeof(p->compound), 0);
    if (f->ref_mode != COMPOUND)
        update(f, p->single, sizeof(p->single), 0);
    if (f->ref_mode != SINGLE)
        update(f, p->comp_ref, sizeof(p->comp_ref), 0);
    update(f, p->y, sizeof(p->y), 0);
    update(f, p->part, sizeof(p->part), 0);

    update(f, p->joint, sizeof(p->joint), 1);
    for (int i = 0; i < 2; ++i) {
        update(f, &p->sign[i], 1, 1);
        update(f, p->mv_class[i], sizeof(p->mv_class[i]), 1);
        update(f, &p->class0[i], 1, 1);
        update(f, p->bits[i], sizeof(p->bits[i]), 1);
    }
    for (int i = 0; i < 2; ++i) {
        update(f, p->class0_fr[i], sizeof(p->class0_fr[i]), 1);
        update(f, p->fr[i], sizeof(p->fr[i]), 1);
    }
    if (f->high_precision)
        for (int i = 0; i < 2; ++i) {
            update(f, &p->class0_hp[i], 1, 1);
            update(f, &p->hp[i], 1, 1);
        }
}

static int has_ref(const Vp9Mi *n, int ref)
{
    return n->ref[0] == ref || n->ref[1] == ref;
}

/* VP9 v0.7, section 9.3.2. */
static int single_context(const Vp9Mi *a, const Vp9Mi *l, int second)
{
    const Vp9Mi *inter = a && a->ref[0] > INTRA ? a : l;
    const Vp9Mi *other = inter == a ? l : a;
    int target = second ? GOLDEN : LAST;

    if (!inter || inter->ref[0] <= INTRA)
        return 2;

    int i_single = inter->ref[1] == NONE;
    int i_has = has_ref(inter, target);
    if (!other || other->ref[0] <= INTRA) {
        if (!second)
            return i_single ? 4 * i_has : 1 + i_has;
        if (i_single && inter->ref[0] == LAST)
            return other ? 3 : 2;
        if (i_single)
            return 4 * i_has;
        return other ? 1 + 2 * i_has : 3 * i_has;
    }

    int o_single = other->ref[1] == NONE;
    int o_has = has_ref(other, target);
    if (i_single && o_single) {
        if (second && inter->ref[0] == LAST)
            return other->ref[0] == LAST ? 3 : 4 * o_has;
        if (second && other->ref[0] == LAST)
            return 4 * i_has;
        return 2 * (i_has + o_has);
    }
    if (!i_single && !o_single) {
        if (!second)
            return 1 + (i_has || o_has);
        return inter->ref[0] == other->ref[0] && inter->ref[1] == other->ref[1]
               ? 3 * i_has : 2;
    }

    int single = i_single ? inter->ref[0] : other->ref[0];
    int compound_has = i_single ? o_has : i_has;
    if (single == target)
        return 3 + compound_has;
    return second && single == LAST ? 1 + 2 * compound_has : compound_has;
}

static int compound_mode_context(const Frame *f, const Vp9Mi *a, const Vp9Mi *l)
{
    const Vp9Mi *single = a && a->ref[1] == NONE ? a : l;
    const Vp9Mi *other = single == a ? l : a;

    if (!a || !l) {
        const Vp9Mi *n = a ? a : l;
        return !n ? 1 : n->ref[1] != NONE ? 3 : n->ref[0] == f->fixed;
    }
    if (single->ref[1] != NONE)
        return 4;
    if (other->ref[1] == NONE)
        return (single->ref[0] == f->fixed) != (other->ref[0] == f->fixed);
    return 2 + (single->ref[0] == f->fixed || single->ref[0] == INTRA);
}

static int compound_ref_context(const Frame *f, const Vp9Mi *a, const Vp9Mi *l)
{
    const Vp9Mi *inter = a && a->ref[0] > INTRA ? a : l;
    const Vp9Mi *other = inter == a ? l : a;
    if (!inter || inter->ref[0] <= INTRA)
        return 2;

    int idx = !f->bias[f->fixed];
    int i_single = inter->ref[1] == NONE;
    int i_ref = inter->ref[i_single ? 0 : idx];
    int target = f->variable[1];
    if (!other)
        return (i_single ? 3 : 4) * (i_ref != target);
    if (other->ref[0] <= INTRA)
        return 1 + 2 * (i_ref != target);

    int o_single = other->ref[1] == NONE;
    int o_ref = other->ref[o_single ? 0 : idx];
    if (i_ref == target && o_ref == target)
        return 0;
    if (i_single && o_single) {
        if ((i_ref == f->fixed && o_ref == f->variable[0]) ||
            (o_ref == f->fixed && i_ref == f->variable[0]))
            return 4;
        return i_ref == o_ref ? 3 : 1;
    }
    if (!i_single && !o_single)
        return i_ref == o_ref ? 4 : 2;
    if ((i_single ? o_ref : i_ref) == target)
        return 1;
    return (i_single ? i_ref : o_ref) == target ? 2 : 4;
}

static int feature(Frame *f, const Vp9Mi *b, int id)
{
    return f->segmented && f->s->feature_on[b->segment][id];
}

static void read_references(Frame *f, Vp9Mi *b, const Vp9Mi *a, const Vp9Mi *l)
{
    Vp9Probs *p = &f->s->probs;
    if (feature(f, b, FORCE_REF)) {
        b->ref[0] = (int8_t)f->s->feature[b->segment][FORCE_REF];
        return;
    }

    int mode = f->ref_mode;
    if (mode == SELECT_REFERENCE)
        mode = (int)bin(f, &p->compound[compound_mode_context(f, a, l)]);
    if (mode == COMPOUND) {
        int idx = f->bias[f->fixed];
        unsigned v = bin(f, &p->comp_ref[compound_ref_context(f, a, l)]);
        b->ref[idx] = (int8_t)f->fixed;
        b->ref[!idx] = (int8_t)f->variable[v];
    } else if (!bin(f, &p->single[single_context(a, l, 0)][0])) {
        b->ref[0] = LAST;
    } else {
        b->ref[0] = bin(f, &p->single[single_context(a, l, 1)][1]) ? ALT : GOLDEN;
    }
}

/* VP9 v0.7, section 6.5.1. */
static const int8_t motion_neighbors[13][8][2] = {
    {{-1,0},{0,-1},{-1,-1},{-2,0},{0,-2},{-2,-1},{-1,-2},{-2,-2}},
    {{-1,0},{0,-1},{-1,-1},{-2,0},{0,-2},{-2,-1},{-1,-2},{-2,-2}},
    {{-1,0},{0,-1},{-1,-1},{-2,0},{0,-2},{-2,-1},{-1,-2},{-2,-2}},
    {{-1,0},{0,-1},{-1,-1},{-2,0},{0,-2},{-2,-1},{-1,-2},{-2,-2}},
    {{0,-1},{-1,0},{1,-1},{-1,-1},{0,-2},{-2,0},{-2,-1},{-1,-2}},
    {{-1,0},{0,-1},{-1,1},{-1,-1},{-2,0},{0,-2},{-1,-2},{-2,-1}},
    {{-1,0},{0,-1},{-1,1},{1,-1},{-1,-1},{-3,0},{0,-3},{-3,-3}},
    {{0,-1},{-1,0},{2,-1},{-1,-1},{-1,1},{0,-3},{-3,0},{-3,-3}},
    {{-1,0},{0,-1},{-1,2},{-1,-1},{1,-1},{-3,0},{0,-3},{-3,-3}},
    {{-1,1},{1,-1},{-1,2},{2,-1},{-1,-1},{-3,0},{0,-3},{-3,-3}},
    {{0,-1},{-1,0},{4,-1},{-1,2},{-1,-1},{0,-3},{-3,0},{2,-1}},
    {{-1,0},{0,-1},{-1,4},{2,-1},{-1,-1},{-3,0},{0,-3},{-1,2}},
    {{-1,3},{3,-1},{-1,4},{4,-1},{-1,-1},{-1,0},{0,-1},{-1,6}},
};
static const uint8_t mode_count[] = {9,9,9,9,9,9,9,9,9,9,0,0,3,1};
static const uint8_t mv_context[] = {2,3,4,1,3,9,0,9,9,5,5,9,5,9,9,9,9,9,6};
static const uint8_t neighbor_subblock[4][2] = {{1,2},{1,3},{3,2},{3,3}};

static int mi_width(int size) { return 1 << max_int(0, log_w[size] - 1); }
static int mi_height(int size) { return 1 << max_int(0, log_h[size] - 1); }

static int same_mv(Vp9Vector a, Vp9Vector b)
{
    return a.y == b.y && a.x == b.x;
}

static Vp9Vector clamp_mv(const Frame *f, Vp9Vector v, int y, int x, int size, int border)
{
    v.y = (int16_t)clip(v.y, -64 * y - border,
                        64 * (f->rows - mi_height(size) - y) + border);
    v.x = (int16_t)clip(v.x, -64 * x - border,
                        64 * (f->cols - mi_width(size) - x) + border);
    return v;
}

static void add_mv(Vp9Vector out[2], int *count, Vp9Vector v)
{
    if (*count < 2 && (*count == 0 || !same_mv(v, out[0])))
        out[(*count)++] = v;
}

static int find_mvs(Frame *f, int y, int x, int size, int ref,
                    int sub, Vp9Vector out[2])
{
    const int8_t (*offset)[2] = motion_neighbors[size];
    const Vp9Mi *candidate[9];
    int counter = 0, count = 0;
    out[0] = out[1] = (Vp9Vector){0, 0};
    Vp9State *s = f->s;
    for (int i = 0; i < 8; ++i) {
        int cy = y + offset[i][0], cx = x + offset[i][1];
        candidate[i] = cy >= 0 && cy < f->rows && cx >= f->tile_left && cx < f->tile_right
                       ? &s->grid[s->current][cy][cx] : 0;
        if (i < 2 && candidate[i])
            counter += mode_count[candidate[i]->mode[3]];
    }
    candidate[8] = f->use_previous ? &s->grid[s->current ^ 1u][y][x] : 0;

    for (int i = 0; i < 9 && count < 2; ++i) {
        const Vp9Mi *n = candidate[i];
        if (n && has_ref(n, ref)) {
            int list = n->ref[0] == ref ? 0 : 1;
            int index = sub >= 0 && i < 2 ? neighbor_subblock[sub][offset[i][1] == 0] : 3;
            add_mv(out, &count, n->mv[list][index]);
        }
    }
    for (int i = 0; i < 9 && count < 2; ++i) {
        const Vp9Mi *n = candidate[i];
        if (!n)
            continue;
        for (int j = 0; j < 2; ++j) {
            int nr = n->ref[j];
            Vp9Vector v = n->mv[j][3];
            if (nr <= INTRA || nr == ref || (j && same_mv(v, n->mv[0][3])))
                continue;
            if (f->bias[nr] != f->bias[ref]) {
                v.y = (int16_t)-v.y;
                v.x = (int16_t)-v.x;
            }
            add_mv(out, &count, v);
        }
    }
    for (int i = 0; i < 2; ++i)
        out[i] = clamp_mv(f, out[i], y, x, size, 128);
    return mv_context[counter];
}

static int use_hp(Vp9Vector mv)
{
    return mv.y > -64 && mv.y < 64 && mv.x > -64 && mv.x < 64;
}

static int mv_component(Frame *f, int component, int hp)
{
    Vp9Probs *p = &f->s->probs;
    unsigned sign = bin(f, &p->sign[component]);
    int cls = tree(f, mv_class_tree, p->mv_class[component], 1);
    int integer = 0, frac, high = 1;
    if (!cls) {
        integer = (int)bin(f, &p->class0[component]);
        frac = tree(f, joint_tree, p->class0_fr[component][integer], 1);
        if (hp)
            high = (int)bin(f, &p->class0_hp[component]);
        /* Section 9.3.4 counts the inferred one when the frame enables HP. */
        else if (f->high_precision)
            count_bin(f, &p->class0_hp[component], 1);
    } else {
        for (int i = 0; i < cls; ++i)
            integer |= (int)bin(f, &p->bits[component][i]) << i;
        integer += 1 << cls;
        frac = tree(f, joint_tree, p->fr[component], 1);
        if (hp)
            high = (int)bin(f, &p->hp[component]);
        else if (f->high_precision)
            count_bin(f, &p->hp[component], 1);
    }
    int magnitude = 8 * integer + 2 * frac + high + 1;
    return sign ? -magnitude : magnitude;
}

static Vp9Vector new_mv(Frame *f, Vp9Vector best)
{
    int joint = tree(f, joint_tree, f->s->probs.joint, 1);
    int hp = f->high_precision && use_hp(best);
    int y = best.y, x = best.x;
    if (joint & 2)
        y += mv_component(f, 0, hp);
    if (joint & 1)
        x += mv_component(f, 1, hp);
    if (y <= -16384 || y >= 16384 || x <= -16384 || x >= 16384)
        f->bools.bad = 1;
    return (Vp9Vector){(int16_t)y, (int16_t)x};
}

static Vp9Vector sub_mv(Frame *f, const Vp9Mi *b, int y, int x, int list,
                        int index, int mode)
{
    Vp9Vector candidates[2], ordered[2] = {{0,0}, {0,0}};
    int count = 0;
    find_mvs(f, y, x, b->size, b->ref[list], index, candidates);
    if (index == 0)
        return candidates[mode - NEAREST];
    if (index == 3) {
        add_mv(ordered, &count, b->mv[list][2]);
        add_mv(ordered, &count, b->mv[list][1]);
    }
    add_mv(ordered, &count, b->mv[list][0]);
    add_mv(ordered, &count, candidates[0]);
    add_mv(ordered, &count, candidates[1]);
    return ordered[mode - NEAREST];
}

static void inter_modes(Frame *f, Vp9Mi *b, const Vp9Mi *a, const Vp9Mi *l,
                        int y, int x)
{
    Vp9Probs *p = &f->s->probs;
    Vp9Vector candidates[2][2];
    int ctx = 0, lists = b->ref[1] > INTRA ? 2 : 1;
    int sub = b->size < B8X8;
    int mode = ZERO;
    for (int i = 0; i < lists; ++i) {
        int c = find_mvs(f, y, x, b->size, b->ref[i], -1, candidates[i]);
        if (!i)
            ctx = c;
        for (int j = 0; j < 2; ++j) {
            Vp9Vector v = candidates[i][j];
            if (!f->high_precision || !use_hp(v)) {
                v.y = (int16_t)(v.y / 2 * 2);
                v.x = (int16_t)(v.x / 2 * 2);
            }
            candidates[i][j] = clamp_mv(f, v, y, x, b->size, 1248);
        }
    }
    if (ctx > 6) {
        f->bools.bad = 1;
        return;
    }
    if (feature(f, b, FORCE_SKIP)) {
        if (sub)
            f->bools.bad = 1;
    } else if (!sub) {
        mode = NEAREST + tree(f, inter_tree, p->inter_mode[ctx], 1);
    }
    b->filter = (uint8_t)f->filter;
    if (f->filter == SWITCHABLE) {
        int af = a && a->ref[0] > INTRA ? a->filter : 3;
        int lf = l && l->ref[0] > INTRA ? l->filter : 3;
        int c = af == lf || lf == 3 ? af : af == 3 ? lf : 3;
        b->filter = (uint8_t)tree(f, filter_tree, p->filter[c], 1);
    }

    int w = sub ? 1 << log_w[b->size] : 2;
    int h = sub ? 1 << log_h[b->size] : 2;
    for (int sy = 0; sy < 2; sy += h)
        for (int sx = 0; sx < 2; sx += w) {
            int index = 2 * sy + sx;
            Vp9Vector mv[2] = {{0,0}, {0,0}};
            if (sub)
                mode = NEAREST + tree(f, inter_tree, p->inter_mode[ctx], 1);
            for (int i = 0; i < lists; ++i) {
                if (mode == NEW)
                    mv[i] = new_mv(f, candidates[i][0]);
                else if (mode != ZERO)
                    mv[i] = sub ? sub_mv(f, b, y, x, i, index, mode)
                                : candidates[i][mode - NEAREST];
            }
            for (int dy = 0; dy < h; ++dy)
                for (int dx = 0; dx < w; ++dx) {
                    int j = index + 2 * dy + dx;
                    b->mode[j] = (uint8_t)mode;
                    b->mv[0][j] = mv[0];
                    b->mv[1][j] = mv[1];
                }
        }
}

static void read_segment(Frame *f, Vp9Mi *b, int y, int x)
{
    if (!f->segmented)
        return;
    Vp9State *s = f->s;
    int w = min_int(f->cols - x, mi_width(b->size));
    int h = min_int(f->rows - y, mi_height(b->size));
    int predicted = 0;
    if (!f->reset_segments) {
        predicted = 7;
        for (int dy = 0; dy < h; ++dy)
            for (int dx = 0; dx < w; ++dx)
                predicted = min_int(predicted, s->segment_map[y + dy][x + dx]);
    }

    if (f->intra) {
        if (f->update_map)
            b->segment = (uint8_t)tree(f, seg_tree, s->seg_probs, 0);
    } else if (!f->update_map) {
        b->segment = (uint8_t)predicted;
    } else {
        unsigned copy = 0;
        if (f->temporal) {
            unsigned ctx = s->seg_above[x] + s->seg_left[y];
            copy = boolean(&f->bools, s->seg_pred[ctx]);
            for (int dx = 0; dx < w; ++dx)
                s->seg_above[x + dx] = (uint8_t)copy;
            for (int dy = 0; dy < h; ++dy)
                s->seg_left[y + dy] = (uint8_t)copy;
        }
        b->segment = (uint8_t)(copy ? predicted : tree(f, seg_tree, s->seg_probs, 0));
    }
}

static void mode_info(Frame *f, Vp9Mi *b, int y, int x)
{
    Vp9State *s = f->s;
    Vp9Probs *p = &s->probs;
    const Vp9Mi *a = y ? &s->grid[s->current][y - 1][x] : 0;
    const Vp9Mi *l = x > f->tile_left ? &s->grid[s->current][y][x - 1] : 0;
    int ctx = (a ? a->skip : 0) + (l ? l->skip : 0);
    b->ref[1] = NONE;
    read_segment(f, b, y, x);
    b->skip = (uint8_t)(feature(f, b, FORCE_SKIP) || bin(f, &p->skip[ctx]));

    int inter = 0;
    if (!f->intra) {
        int ai = a && a->ref[0] == INTRA, li = l && l->ref[0] == INTRA;
        ctx = a && l ? (ai && li ? 3 : ai || li) : 2 * (ai || li);
        inter = feature(f, b, FORCE_REF) ? s->feature[b->segment][FORCE_REF] > INTRA
                                         : (int)bin(f, &p->inter[ctx]);
    }
    int max = max_tx[b->size];
    if (max && (!b->skip || !inter) && f->tx_mode == 4) {
        int at = a && !a->skip ? a->tx : max;
        int lt = l && !l->skip ? l->tx : max;
        if (!a)
            at = lt;
        if (!l)
            lt = at;
        b->tx = (uint8_t)tree(f, tx_tree[max], p->tx[max][at + lt > max], 1);
    } else {
        b->tx = (uint8_t)min_int(max, f->tx_mode);
    }

    if (inter) {
        read_references(f, b, a, l);
        inter_modes(f, b, a, l, y, x);
        return;
    }

    int w = b->size < B8X8 ? 1 << log_w[b->size] : 2;
    int h = b->size < B8X8 ? 1 << log_h[b->size] : 2;
    int mode = 0;
    for (int sy = 0; sy < 2; sy += h)
        for (int sx = 0; sx < 2; sx += w) {
            if (f->intra) {
                int am = sy ? b->mode[sx] : a ? a->mode[2 + sx] : 0;
                int lm = sx ? b->mode[2 * sy] : l ? l->mode[2 * sy + 1] : 0;
                mode = tree(f, intra_tree, VIDEO_L1_TABLE(kf_y_mode_probs)[am][lm], 0);
            } else {
                mode = tree(f, intra_tree, p->y[size_group[b->size]], 1);
            }
            for (int dy = 0; dy < h; ++dy)
                for (int dx = 0; dx < w; ++dx)
                    b->mode[2 * (sy + dy) + sx + dx] = (uint8_t)mode;
        }
    b->uv = (uint8_t)tree(f, intra_tree, f->intra ? kf_uv_mode_probs[mode] : p->uv[mode], !f->intra);
}

enum { DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST };

/* VP9 v0.7, sections 6.4.26 and 10.2. */
static const uint8_t mode_transform[] = {0,1,2,0,3,1,2,2,1,3,0,0,0,0};
static const uint8_t energy[] = {0,1,2,3,3,4,4,5,5,5,5};
static const uint8_t band_small[] = {0,1,1,2,2,2,3,3,3,3,4,4,4,5,5,5};
static const uint8_t cat_base[] = {5,7,11,19,35,67};
static const uint8_t cat_bits[] = {1,2,3,4,5,14};
static const uint8_t cat_probs[][14] = {
    {159}, {165,145}, {173,148,140}, {176,155,140,135},
    {180,157,141,134,130},
    {254,254,254,252,249,243,230,196,177,153,140,133,130,129},
};
static const uint16_t *coefficient_scan(int size, int type)
{
    static const uint16_t *const small[2][4] = {
        {default_scan_4x4, row_scan_4x4, col_scan_4x4, default_scan_4x4},
        {default_scan_8x8, row_scan_8x8, col_scan_8x8, default_scan_8x8},
    };
    if (size < 2)
        return small[size][type];
    if (size == 3)
        return VIDEO_L1_TABLE(default_scan_32x32);
    if (type == ADST_DCT)
        return VIDEO_L1_TABLE(row_scan_16x16);
    if (type == DCT_ADST)
        return VIDEO_L1_TABLE(col_scan_16x16);
    return VIDEO_L1_TABLE(default_scan_16x16);
}

static int token(Frame *f, const uint8_t *p)
{
    if (!bin(f, p + 1))
        return 0;
    if (!bin(f, p + 2))
        return 1;
    unsigned base = (p[2] - 1u) >> 1;
    int node = 4;
    do {
        int idx = (node >> 1) - 2;
        unsigned prob = VIDEO_L1_TABLE(pareto_table)[base][idx];
        if (!(p[2] & 1u))
            prob = (prob + VIDEO_L1_TABLE(pareto_table)[base + 1][idx]) >> 1;
        node = token_tree[node + boolean(&f->bools, prob)];
    } while (node > 0);
    return -node;
}

static int band_index(int tx, int i)
{
    if (!tx || i < 10)
        return band_small[i];
    return i < 21 ? 4 : 5;
}

static int transform(Frame *f, const Vp9Mi *b, int y, int x,
                     int plane, int ty, int tx, int size, int idx)
{
    Vp9State *s = f->s;
    int inter = b->ref[0] > INTRA;
    int type = DCT_DCT;
    if (!plane && size != 3 && (size || (!f->lossless && !inter)))
        type = mode_transform[b->mode[b->size < B8X8 ? idx : 3]];
    const uint16_t *scan = coefficient_scan(size, type);
    int span = 4 << size, step = 1 << size;
    int max_y = f->rows << !plane, max_x = f->cols << !plane;
    int left = 0, above = 0, ctx, eob = 1, i;
    uint8_t cache[1024];
    zero_bytes(cache, (size_t)(span * span));
    for (int j = 0; j < step; ++j) {
        if (ty + j < max_y)
            left |= s->nz_left[plane][ty + j];
        if (tx + j < max_x)
            above |= s->nz_above[plane][tx + j];
    }
    ctx = left + above;
    for (i = 0; i < span * span && !f->bools.bad && !s->status; ++i) {
        int pos = scan[i];
        if (i) {
            int has_above = pos >= span, has_left = (pos & (span - 1)) != 0;
            int a = has_above ? pos - span : pos - 1;
            int l = has_left ? pos - 1 : pos - span;
            if (has_above && has_left) {
                if (type == ADST_DCT)
                    a = l;
                if (type == DCT_ADST)
                    l = a;
            }
            ctx = (1 + cache[a] + cache[l]) >> 1;
        }
        const uint8_t *p = s->probs.coef[size][!!plane][inter][band_index(size, i)][ctx];
        if (eob && !bin(f, p))
            break;
        int t = token(f, p);
        cache[pos] = energy[t];
        eob = t != 0;
        if (!eob)
            continue;

        int level = t;
        if (t >= 5) {
            int cat = t - 5;
            int extra = 0;
            for (int n = 0; n < cat_bits[cat]; ++n)
                extra = 2 * extra + (int)boolean(&f->bools, cat_probs[cat][n]);
            level = cat_base[cat] + extra;
        }
        if (literal(&f->bools, 1))
            level = -level;
        const int32_t v[] = {(int32_t)s->frame,y,x,plane,4*ty,4*tx,size+2,pos,level};
        output(f, 'C', v, sizeof(v) / sizeof(v[0]));
    }
    return i != 0;
}

static int residual(Frame *f, const Vp9Mi *b, int y, int x)
{
    int w = max_int(1, log_w[b->size]), h = max_int(1, log_h[b->size]);
    int any = 0;
    for (int plane = 0; plane < 3; ++plane) {
        int sx = x << !plane, sy = y << !plane;
        int size = min_int(b->tx, min_int(w, h) - !!plane);
        int step = 1 << size, idx = 0;
        for (int dy = 0; dy < (1 << (h - !!plane)); dy += step)
            for (int dx = 0; dx < (1 << (w - !!plane)); dx += step, ++idx) {
                int ty = sy + dy, tx = sx + dx;
                int nz = 0;
                if (!b->skip && ty < (f->rows << !plane) && tx < (f->cols << !plane))
                    nz = transform(f, b, y, x, plane, ty, tx, size, idx);
                any |= nz;
                for (int i = 0; i < step; ++i) {
                    f->s->nz_above[plane][tx + i] = (uint8_t)nz;
                    f->s->nz_left[plane][ty + i] = (uint8_t)nz;
                }
            }
    }
    return any;
}

static void block(Frame *f, int y, int x, int size)
{
    if (f->bools.bad || f->s->status)
        return;
    Vp9Mi b = {0};
    Vp9State *s = f->s;
    b.size = (uint8_t)size;
    mode_info(f, &b, y, x);
    if (f->bools.bad)
        return;
    int inter = b.ref[0] > INTRA;
#ifdef TENSIX_VIDEO_RECONSTRUCT
    int coded_skip = b.skip;
#endif
    int any = residual(f, &b, y, x);
    if (inter && size >= B8X8 && !any)
        b.skip = 1;

    int q = f->q;
    if (feature(f, &b, ALT_Q))
        q = clip((s->seg_absolute ? 0 : q) + s->feature[b.segment][ALT_Q], 0, 255);
    const int32_t v[] = {
        (int32_t)s->frame,y,x,size,b.segment,b.skip,b.tx+2,inter,b.mode[3],b.uv,b.filter,
        b.ref[0],b.ref[1],q,b.mv[0][3].y,b.mv[0][3].x,b.mv[1][3].y,b.mv[1][3].x
    };
    output(f, 'B', v, sizeof(v) / sizeof(v[0]));
    if (size < B8X8) {
        for (int i = 0; i < 4; ++i) {
            const int32_t sub[] = {(int32_t)s->frame,y,x,i,b.mode[i],
                                   b.mv[0][i].y,b.mv[0][i].x,b.mv[1][i].y,b.mv[1][i].x};
            output(f, 'P', sub, sizeof(sub) / sizeof(sub[0]));
        }
    }
#ifdef TENSIX_VIDEO_RECONSTRUCT
    recon_block(f, &b, y, x, coded_skip, q);
#endif
    for (int dy = 0; dy < mi_height(size) && y + dy < f->rows; ++dy)
        for (int dx = 0; dx < mi_width(size) && x + dx < f->cols; ++dx)
            copy_bytes(&s->grid[s->current][y + dy][x + dx], &b, sizeof(b));
}

static void partition(Frame *f, int y, int x, int log)
{
    Vp9State *s = f->s;
    if (y >= f->rows || x >= f->cols || f->bools.bad || s->status)
        return;
    int span = 1 << log, half = span >> 1;
    int above = 0, left = 0;
    for (int j = 0; j < span; ++j) {
        above |= s->part_above[x + j];
        left |= s->part_left[y + j];
    }
    int ctx = 4 * log + 2 * ((left >> (3 - log)) & 1) + ((above >> (3 - log)) & 1);
    const uint8_t *p = f->intra ? kf_partition_probs[ctx] : s->probs.part[ctx];
    int has_rows = y + half < f->rows, has_cols = x + half < f->cols;
    int part;
    if (has_rows && has_cols)
        part = tree(f, part_tree, p, !f->intra);
    else {
        if (has_cols)
            part = boolean(&f->bools, p[1]) ? 3 : 1;
        else if (has_rows)
            part = boolean(&f->bools, p[2]) ? 3 : 2;
        else
            part = 3;
        if (!f->intra) {
            count_bin(f, p, 1);
            count_bin(f, p + 1, part != 1);
            if (part != 1)
                count_bin(f, p + 2, part == 3);
        }
    }

    int size = subsize[part][log];
    if (!log || part != 3) {
        block(f, y, x, size);
        if (log && part == 1 && has_rows)
            block(f, y + half, x, size);
        if (log && part == 2 && has_cols)
            block(f, y, x + half, size);
        for (int j = 0; j < span; ++j) {
            s->part_above[x + j] = (uint8_t)(15 >> log_w[size]);
            s->part_left[y + j] = (uint8_t)(15 >> log_h[size]);
        }
    } else {
        partition(f, y, x, log - 1);
        partition(f, y, x + half, log - 1);
        partition(f, y + half, x, log - 1);
        partition(f, y + half, x + half, log - 1);
    }
}

static void finish_bool(Reader *r)
{
    if (!r->bad && r->bit && raw(r, 8 - r->bit))
        r->bad = 1;
    while (!r->bad && r->byte < r->len)
        if (r->buf[r->byte++])
            r->bad = 1;
}

static int tile_offset(int i, int extent, int log)
{
    return min_int(extent, ((i * ((extent + 7) >> 3)) >> log) << 3);
}

static void tiles(Frame *f, const uint8_t *buf, uint32_t len)
{
    Vp9State *s = f->s;
    int cols = 1 << f->tile_cols, rows = 1 << f->tile_rows;
    zero_bytes(s->part_above, sizeof(s->part_above));
    zero_bytes(s->seg_above, sizeof(s->seg_above));
    zero_bytes(s->nz_above, sizeof(s->nz_above));
    for (int ty = 0; ty < rows; ++ty)
        for (int tx = 0; tx < cols; ++tx) {
            uint32_t size = len;
            if (ty != rows - 1 || tx != cols - 1) {
                if (len < 4) {
                    f->bools.bad = 1;
                    return;
                }
                size = ((uint32_t)buf[0] << 24) | ((uint32_t)buf[1] << 16) |
                       ((uint32_t)buf[2] << 8) | buf[3];
                buf += 4;
                len -= 4;
            }
            if (!size || size > len) {
                f->bools.bad = 1;
                return;
            }
            start_bool(&f->bools, buf, size);
            f->tile_left = tile_offset(tx, f->cols, f->tile_cols);
            f->tile_right = tile_offset(tx + 1, f->cols, f->tile_cols);
            int end = tile_offset(ty + 1, f->rows, f->tile_rows);
#ifdef TENSIX_VIDEO_RECONSTRUCT
            recon_tile(f, (unsigned)(ty * cols + tx), tile_offset(ty, f->rows, f->tile_rows), end, 0);
#endif
            for (int y = tile_offset(ty, f->rows, f->tile_rows);
                 y < end && !f->bools.bad && !s->status; y += 8) {
                zero_bytes(s->part_left + y, 8);
                zero_bytes(s->seg_left + y, 8);
                for (int plane = 0; plane < 3; ++plane)
                    zero_bytes(s->nz_left[plane] + (y << !plane), 8u << !plane);
                for (int x = f->tile_left; x < f->tile_right; x += 8) {
#ifdef TENSIX_VIDEO_RECONSTRUCT
                    recon_superblock(f, 0);
#endif
                    partition(f, y, x, 3);
#ifdef TENSIX_VIDEO_RECONSTRUCT
                    if (!f->bools.bad && !s->status)
                        recon_superblock(f, 1);
#endif
                }
            }
            finish_bool(&f->bools);
            if (f->bools.bad || s->status)
                return;
#ifdef TENSIX_VIDEO_RECONSTRUCT
            recon_tile(f, 0, 0, 0, 1);
#endif
            buf += size;
            len -= size;
        }
}

static unsigned probability(uint32_t zeros, uint32_t total)
{
    /* Long division of the rounded numerator, with a quotient at most 256. */
    uint64_t rem = (uint64_t)zeros * 256 + (total >> 1);
    unsigned value = 0;
    for (int bit = 8; bit >= 0; --bit) {
        uint64_t d = (uint64_t)total << bit;
        if (rem >= d) {
            rem -= d;
            value |= 1u << bit;
        }
    }
    return (unsigned)clip((int)value, 1, 255);
}

static void adapt(Frame *f)
{
    Vp9State *s = f->s;
    uint8_t *cur = (uint8_t *)&s->probs;
    const uint8_t *prior = (const uint8_t *)&s->context[f->slot];
    size_t coef_end = sizeof(s->probs.coef);
    size_t end = f->intra ? coef_end : sizeof(s->probs);
    for (size_t i = 0; i < end; ++i) {
        uint32_t n = s->counts[i][0] + s->counts[i][1];
        unsigned saturation = i < coef_end ? 24 : 20;
        unsigned weight_max = i < coef_end && (f->intra || !s->previous_key) ? 112 : 128;
        if (n) {
            unsigned weight = weight_max * (n < saturation ? n : saturation) / saturation;
            unsigned observed = probability(s->counts[i][0], n);
            cur[i] = (uint8_t)((prior[i] * (256 - weight) + observed * weight + 128) >> 8);
        } else {
            cur[i] = prior[i];
        }
    }
}

static int frame(Vp9State *s, const uint8_t *buf, uint32_t len, Vp9Emit emit, void *opaque)
{
    Frame f = {0};
    Reader r = {0};
    int existing = -1;
    unsigned compressed = 0;
    f.s = s;
    f.emit = emit;
    f.opaque = opaque;
    r.buf = buf;
    r.len = len;
    if (s->frame > INT32_MAX)
        return VP9_LIMIT;
    int status = uncompressed_header(&f, &r, &compressed, &existing);
    if (status)
        return status;

    if (existing >= 0) {
        for (unsigned n = 0; n < r.len && !r.bad; ++n) {
            if (r.byte >= r.len)
                break;
            if (raw(&r, 8 - r.bit))
                return VP9_INVALID;
        }
        const Vp9Size *ref = &s->reference[existing];
        const int32_t v[] = {(int32_t)s->frame,(int32_t)ref->width,(int32_t)ref->height,
                             (int32_t)ref->render_width,(int32_t)ref->render_height,
                             1,0,0,existing,-1,0,0,0,0,0,-1,-1,-1};
        output(&f, 'F', v, sizeof(v) / sizeof(v[0]));
#ifdef TENSIX_VIDEO_RECONSTRUCT
        recon_header(&f, existing);
#endif
        ++s->frame;
        return s->status;
    }

    copy_bytes(&s->probs, &s->context[f.slot], sizeof(s->probs));
    zero_bytes(s->counts, sizeof(s->counts));
    start_bool(&f.bools, buf + r.byte, compressed);
    compressed_header(&f);
    finish_bool(&f.bools);
    if (f.bools.bad)
        return VP9_INVALID;

    const int32_t v[] = {(int32_t)s->frame,(int32_t)s->size.width,(int32_t)s->size.height,
                         (int32_t)s->size.render_width,(int32_t)s->size.render_height,
                         f.show,f.key,f.intra,-1,f.q,s->delta_q[0],s->delta_q[1],s->delta_q[2],
                         1<<f.tile_cols,1<<f.tile_rows,f.ref_index[LAST],f.ref_index[GOLDEN],
                         f.ref_index[ALT]};
    output(&f, 'F', v, sizeof(v) / sizeof(v[0]));
#ifdef TENSIX_VIDEO_RECONSTRUCT
    recon_header(&f, -1);
#endif
    for (int y = 0; y < f.rows; ++y)
        zero_bytes(s->grid[s->current][y], (size_t)f.cols * sizeof(Vp9Mi));
    tiles(&f, buf + r.byte + compressed, len - r.byte - compressed);
    if (s->status)
        return s->status;
    if (f.bools.bad)
        return VP9_INVALID;
    if (!f.parallel)
        adapt(&f);
    if (f.refresh)
        copy_bytes(&s->context[f.slot], &s->probs, sizeof(s->probs));

    if (f.segmented && f.update_map) {
        for (int y = 0; y < f.rows; ++y)
            for (int x = 0; x < f.cols; ++x)
                s->segment_map[y][x] = s->grid[s->current][y][x].segment;
    } else if (f.reset_segments) {
        for (int y = 0; y < f.rows; ++y)
            zero_bytes(s->segment_map[y], (size_t)f.cols);
    }
    for (int i = 0; i < 8; ++i)
        if (f.refresh_mask & (1 << i))
            copy_bytes(&s->reference[i], &s->size, sizeof(s->size));
    copy_bytes(&s->previous, &s->size, sizeof(s->size));
    s->previous_key = (uint32_t)f.key;
    s->previous_show = (uint32_t)f.show;
    s->current ^= 1u;
    ++s->frame;
    return VP9_OK;
}

int vp9_parse(Vp9State *s, const uint8_t *buf, uint32_t len, Vp9Emit emit, void *opaque)
{
    if (s->status)
        return s->status;
    if (!len || !buf)
        return VP9_INVALID;

    uint32_t sizes[8] = {len};
    unsigned num = 1, marker = buf[len - 1];
    if ((marker & 0xe0) == 0xc0) {
        unsigned n = (marker & 7) + 1;
        unsigned width = ((marker >> 3) & 3) + 1;
        unsigned index_len = 2 + n * width;
        if (len >= index_len && buf[len - index_len] == marker) {
            const uint8_t *idx = buf + len - index_len + 1;
            uint32_t left = len - index_len;
            num = n;
            for (unsigned i = 0; i < n; ++i) {
                uint32_t size = 0;
                for (unsigned j = 0; j < width; ++j)
                    size |= (uint32_t)*idx++ << (8 * j);
                if (!size || size > left)
                    return VP9_INVALID;
                sizes[i] = size;
                left -= size;
            }
            if (left)
                return VP9_INVALID;
        }
    }

    for (unsigned i = 0; i < num && !s->status; ++i) {
        s->status = frame(s, buf, sizes[i], emit, opaque);
        buf += sizes[i];
    }
    return s->status;
}
