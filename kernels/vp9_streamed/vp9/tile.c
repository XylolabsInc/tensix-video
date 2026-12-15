// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

enum {
    B4X4, B4X8, B8X4, B8X8, B8X16, B16X8, B16X16, B16X32, B32X16,
    B32X32, B32X64, B64X32, B64X64
};
enum { PART_NONE, PART_HORZ, PART_VERT, PART_SPLIT };
enum { NEAREST = 10, NEAR, ZERO, NEW };
enum { SEG_REF = 2, SEG_SKIP };
enum { DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST };

static const uint8_t log_w4[13] = {0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4};
static const uint8_t log_h4[13] = {0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4};
static const uint8_t y_group[13] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3};

/* Positive entries point to another node. Nonpositive entries are leaves. */
static const int8_t partition_tree[] = {0, 2, -1, 4, -2, -3};
static const int8_t segment_tree[] = {2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7};
static const int8_t intra_tree[] = {
    0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7
};
static const int8_t inter_tree[] = {-2, 2, 0, 4, -1, -3};
static const int8_t filter_tree[] = {0, 2, -1, -2};
static const int8_t mv_joint_tree[] = {0, 2, -1, 4, -2, -3};
static const int8_t mv_class_tree[] = {
    0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10
};
static const int8_t token_suffix_tree[] = {
    2, 6, -2, 4, -3, -4, 8, 10, -5, -6, 12, 14, -7, -8, -9, -10
};

typedef struct {
    Vp9 *s;
    Vp9Tile *tile;
    Vp9Counts *counts;
    Vp9Bool bits;
    Vp9Emit emit;
    void *user;
    unsigned index;
    uint8_t left_partition[8], left_seg[8], left_nonzero[3][16];
} TileWork;

static inline void count_bit(TileWork *w, const uint8_t *prob, unsigned bit)
{
    if (w->counts) {
        uintptr_t offset = (uintptr_t)prob - (uintptr_t)&w->s->probs;
        ++w->counts->branch[offset][bit];
    }
}

static __attribute__((noinline)) unsigned model_bit(TileWork *w, const uint8_t *prob)
{
    unsigned b = vp9_read_bool(&w->bits, *prob);
    if (w->counts) {
        uintptr_t offset = (uintptr_t)prob - (uintptr_t)&w->s->probs;
        ++w->counts->branch[offset][b];
    }
    return b;
}

static __attribute__((noinline)) unsigned read_tree(TileWork *w, const int8_t *tree, const uint8_t *prob,
                                                    int adapt)
{
    uint32_t range = w->bits.range;
    uint32_t value = w->bits.value;
    int32_t buffered = w->bits.buffered;
    const uint8_t *next = w->bits.next;
    const uint8_t *end = w->bits.end;
    uint32_t (*cnt)[2] = (adapt && w->counts) ? (w->counts->branch + ((uintptr_t)prob - (uintptr_t)&w->s->probs)) : 0;
    int node = 0;
    do {
        unsigned idx = (unsigned)node >> 1;
        uint32_t split = 1u + (((range - 1u) * prob[idx]) >> 8);
        uint32_t thresh = split << 24;
        uint32_t bit = value >= thresh;
        if (bit) { range -= split; value -= thresh; } else { range = split; }
        unsigned shift = (unsigned)__builtin_clz(range) - 24u;
        range <<= shift;
        value <<= shift;
        buffered -= (int32_t)shift;
        if (__builtin_expect(buffered < 0, 0)) {
            if (__builtin_expect((unsigned)(end - next) >= 3u, 1)) {
                uint32_t word = ((uint32_t)next[0] << 16) | ((uint32_t)next[1] << 8) | next[2];
                value |= word << -buffered;
                next += 3;
                buffered += 24;
            } else {
                w->bits.range = range; w->bits.value = value;
                w->bits.buffered = buffered; w->bits.next = next;
                vp9_bool_refill_slow(&w->bits);
                range = w->bits.range; value = w->bits.value;
                buffered = w->bits.buffered; next = w->bits.next; end = w->bits.end;
            }
        }
        if (cnt) ++cnt[idx][bit];
        node = tree[node + bit];
    } while (node > 0);
    w->bits.range = range;
    w->bits.value = value;
    w->bits.buffered = buffered;
    w->bits.next = next;
    w->bits.end = end;
    return (unsigned)-node;
}

static unsigned mi_extent(unsigned log4)
{
    return 1u << (log4 ? log4 - 1 : 0);
}

static Vp9Neighbor *neighbor(Vp9 *s, unsigned r, unsigned c)
{
    if (r < s->sb_row) {
        unsigned row = r + 3 - s->sb_row;
        if (c < s->sb_col)
            return &s->above_left[row][c + 3 - s->sb_col];
        return &s->above[row][c - s->above_origin];
    }
    return &s->sb_neighbors[r - s->sb_row][c + 3 - s->sb_col];
}

static unsigned read_segment(TileWork *w, Vp9Block *b, unsigned bw, unsigned bh)
{
    Vp9 *s = w->s;
    const Vp9Frame *f = &s->frame;
    if (!f->seg_enabled)
        return 0;
    if (f->intra || (f->seg_update_map && !f->seg_temporal))
        return f->seg_update_map ? read_tree(w, segment_tree, f->seg_tree, 0) : 0;

    unsigned r = b->mi_row, c = b->mi_col;
    unsigned width = vp9_min(bw, f->mi_cols - c);
    unsigned height = vp9_min(bh, f->mi_rows - r);
    unsigned predicted = 0;
    if (!s->reset_segment && !s->seg_cleared) {
        predicted = 7;
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = 0; x < width; ++x)
                predicted = vp9_min(predicted, s->prev_seg_sb[(r + y) & 7][(c + x) & 7]);
    }

    if (!f->seg_update_map)
        return predicted;
    unsigned left = r & 7;
    b->segment_predicted = vp9_read_bool(&w->bits,
        f->seg_pred[w->left_seg[left] + s->above_seg[c - s->above_origin]]);
    for (unsigned x = 0; x < width; ++x)
        s->above_seg[c - s->above_origin + x] = b->segment_predicted;
    for (unsigned y = 0; y < height; ++y)
        w->left_seg[left + y] = b->segment_predicted;
    return b->segment_predicted ? predicted : read_tree(w, segment_tree, f->seg_tree, 0);
}

static int segment_feature(const Vp9 *s, const Vp9Block *b, unsigned feature)
{
    return s->frame.seg_enabled && s->pending_params.feature_enabled[b->segment][feature];
}

static unsigned tx_size(TileWork *w, unsigned max_tx, int select,
                        const Vp9Neighbor *above, const Vp9Neighbor *left)
{
    unsigned mode = w->s->frame.tx_mode;
    if (!max_tx || !select || mode != VP9_TX_SELECT)
        return vp9_min(max_tx, mode);
    unsigned a = above && !above->skip ? above->tx : max_tx;
    unsigned l = left && !left->skip ? left->tx : max_tx;
    if (!above)
        a = l;
    if (!left)
        l = a;
    const uint8_t *p = w->s->probs.tx[max_tx][a + l > max_tx];
    unsigned tx = 0;
    while (tx < max_tx && model_bit(w, &p[tx]))
        ++tx;
    return tx;
}

static unsigned inter_context(const Vp9Neighbor *a, const Vp9Neighbor *l)
{
    if (a && l) {
        unsigned intra = (a->ref[0] == VP9_INTRA) + (l->ref[0] == VP9_INTRA);
        return intra == 2 ? 3 : intra;
    }
    const Vp9Neighbor *n = a ? a : l;
    return n && n->ref[0] == VP9_INTRA ? 2 : 0;
}

static void intra_modes(TileWork *w, Vp9Block *b, unsigned size,
                       const Vp9Neighbor *above, const Vp9Neighbor *left)
{
    int key_probs = w->s->frame.intra;
    unsigned width = size < B8X8 ? 1u << log_w4[size] : 2;
    unsigned height = size < B8X8 ? 1u << log_h4[size] : 2;
    for (unsigned y = 0; y < 2; y += height) {
        for (unsigned x = 0; x < 2; x += width) {
            const uint8_t *p = w->s->probs.y_mode[y_group[size]];
            if (key_probs) {
                unsigned a = y ? b->y_mode[x] : above ? above->mode[2 + x] : 0;
                unsigned l = x ? b->y_mode[2 * y] : left ? left->mode[1 + 2 * y] : 0;
                p = vp9_intra_y[a][l];
            }
            unsigned mode = read_tree(w, intra_tree, p, !key_probs);
            for (unsigned dy = 0; dy < height; ++dy)
                for (unsigned dx = 0; dx < width; ++dx)
                    b->y_mode[2 * (y + dy) + x + dx] = mode;
        }
    }
    unsigned mode = b->y_mode[3];
    const uint8_t *p = key_probs ? vp9_intra_uv[mode] : w->s->probs.uv_mode[mode];
    b->uv_mode = read_tree(w, intra_tree, p, !key_probs);
}

static unsigned has_ref(const Vp9Neighbor *n, unsigned ref)
{
    return n->ref[0] == ref || n->ref[1] == ref;
}

static unsigned compound_context(const Vp9Neighbor *a, const Vp9Neighbor *l,
                                 unsigned fixed)
{
    if (!a || !l) {
        const Vp9Neighbor *n = a ? a : l;
        return !n ? 1 : n->ref[1] ? 3 : n->ref[0] == fixed;
    }
    int ac = a->ref[1] != 0, lc = l->ref[1] != 0;
    if (ac && lc)
        return 4;
    if (!ac && !lc)
        return (a->ref[0] == fixed) ^ (l->ref[0] == fixed);
    unsigned single = ac ? l->ref[0] : a->ref[0];
    return 2 + (single == fixed || single == VP9_INTRA);
}

static unsigned compound_ref_context(const Vp9Neighbor *a, const Vp9Neighbor *l,
                                     unsigned fixed, unsigned v0, unsigned v1,
                                     unsigned variable_index)
{
    unsigned av = a ? a->ref[a->ref[1] ? variable_index : 0] : 0;
    unsigned lv = l ? l->ref[l->ref[1] ? variable_index : 0] : 0;
    if (!av || !lv) {
        if (!av && !lv)
            return 2;
        const Vp9Neighbor *n = av ? a : l;
        unsigned different = (av ? av : lv) != v1;
        if (a && l)
            return 1 + 2 * different;
        return (n->ref[1] ? 4 : 3) * different;
    }
    if (av == v1 && lv == v1)
        return 0;
    int ac = a->ref[1] != 0, lc = l->ref[1] != 0;
    if (!ac && !lc) {
        if ((av == fixed && lv == v0) || (lv == fixed && av == v0))
            return 4;
        return av == lv ? 3 : 1;
    }
    if (ac && lc)
        return av == lv ? 4 : 2;
    unsigned variable = ac ? av : lv;
    unsigned single = ac ? lv : av;
    if (variable == v1)
        return 1;
    return single == v1 ? 2 : 4;
}

static unsigned single_last_context(const Vp9Neighbor *a, const Vp9Neighbor *l)
{
    int ai = a && a->ref[0] != VP9_INTRA;
    int li = l && l->ref[0] != VP9_INTRA;
    if (!ai || !li) {
        if (!ai && !li)
            return 2;
        const Vp9Neighbor *n = ai ? a : l;
        return n->ref[1] ? 1 + has_ref(n, VP9_LAST) : 4 * has_ref(n, VP9_LAST);
    }
    int ac = a->ref[1] != 0, lc = l->ref[1] != 0;
    if (!ac && !lc)
        return 2 * (has_ref(a, VP9_LAST) + has_ref(l, VP9_LAST));
    if (ac && lc)
        return 1 + (has_ref(a, VP9_LAST) || has_ref(l, VP9_LAST));
    return 3 * has_ref(ac ? l : a, VP9_LAST) + has_ref(ac ? a : l, VP9_LAST);
}

static unsigned single_golden_context(const Vp9Neighbor *a, const Vp9Neighbor *l)
{
    int ai = a && a->ref[0] != VP9_INTRA;
    int li = l && l->ref[0] != VP9_INTRA;
    if (!ai || !li) {
        if (!ai && !li)
            return 2;
        const Vp9Neighbor *n = ai ? a : l;
        unsigned both = a && l;
        unsigned golden = has_ref(n, VP9_GOLDEN);
        if (n->ref[1])
            return both ? 1 + 2 * golden : 3 * golden;
        return n->ref[0] == VP9_LAST ? 2 + both : 4 * golden;
    }
    int ac = a->ref[1] != 0, lc = l->ref[1] != 0;
    if (ac && lc)
        return a->ref[0] == l->ref[0] && a->ref[1] == l->ref[1]
             ? 3 * has_ref(a, VP9_GOLDEN) : 2;
    if (!ac && !lc) {
        if (a->ref[0] == VP9_LAST && l->ref[0] == VP9_LAST)
            return 3;
        unsigned weight = (a->ref[0] == VP9_LAST || l->ref[0] == VP9_LAST) ? 4 : 2;
        return weight * (has_ref(a, VP9_GOLDEN) + has_ref(l, VP9_GOLDEN));
    }
    unsigned single = ac ? l->ref[0] : a->ref[0];
    unsigned golden = has_ref(ac ? a : l, VP9_GOLDEN);
    if (single == VP9_GOLDEN)
        return 3 + golden;
    return single == VP9_ALTREF ? golden : 1 + 2 * golden;
}

static void block_refs(TileWork *w, Vp9Block *b, const Vp9Neighbor *a,
                       const Vp9Neighbor *l)
{
    const Vp9Frame *f = &w->s->frame;
    const Vp9Probs *p = &w->s->probs;
    if (segment_feature(w->s, b, SEG_REF)) {
        b->ref[0] = w->s->pending_params.feature[b->segment][SEG_REF];
        return;
    }
    unsigned compound = f->reference_mode;
    if (compound == VP9_REFERENCE_SELECT)
        compound = model_bit(w, &p->comp_mode[compound_context(a, l, f->fixed_ref)]);
    if (compound) {
        unsigned fixed = f->sign_bias[f->fixed_ref], variable = fixed ^ 1;
        unsigned ctx = compound_ref_context(a, l, f->fixed_ref, f->variable_ref[0],
                                            f->variable_ref[1], variable);
        b->ref[fixed] = f->fixed_ref;
        b->ref[variable] = f->variable_ref[model_bit(w, &p->comp_ref[ctx])];
    } else if (!model_bit(w, &p->single_ref[single_last_context(a, l)][0])) {
        b->ref[0] = VP9_LAST;
    } else {
        b->ref[0] = VP9_GOLDEN + model_bit(w, &p->single_ref[single_golden_context(a, l)][1]);
    }
}

/* Motion candidate geometry, indexed by the prediction block size. */
static const int8_t mv_offset[13][8][2] = {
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
    {{-1,3},{3,-1},{-1,4},{4,-1},{-1,-1},{-1,0},{0,-1},{-1,6}}
};

static const Vp9Mv zero_mv = {0, 0};

static int equal_mv(Vp9Mv a, Vp9Mv b)
{
    return a.row == b.row && a.col == b.col;
}

static void offer_mv(Vp9Mv list[2], unsigned *count, Vp9Mv candidate)
{
    if (*count < 2 && (*count == 0 || !equal_mv(list[0], candidate)))
        list[(*count)++] = candidate;
}

static Vp9Mv clamp_mv(const Vp9Frame *f, const Vp9Block *b, unsigned size,
                      Vp9Mv mv, int border)
{
    int lo_r = -(int)b->mi_row * 64 - border;
    int lo_c = -(int)b->mi_col * 64 - border;
    int hi_r = ((int)f->mi_rows - (int)b->mi_row - (int)mi_extent(log_h4[size])) * 64 + border;
    int hi_c = ((int)f->mi_cols - (int)b->mi_col - (int)mi_extent(log_w4[size])) * 64 + border;
    mv.row = mv.row < lo_r ? lo_r : mv.row > hi_r ? hi_r : mv.row;
    mv.col = mv.col < lo_c ? lo_c : mv.col > hi_c ? hi_c : mv.col;
    return mv;
}

static void different_ref(const Vp9Frame *f, Vp9Mv list[2], unsigned *count,
                           unsigned ref, const uint8_t refs[2], const Vp9Mv mv[2])
{
    for (unsigned i = 0; i < 2 && *count < 2; ++i) {
        if (refs[i] && refs[i] != ref && (!i || !equal_mv(mv[0], mv[1]))) {
            Vp9Mv candidate = mv[i];
            if (f->sign_bias[refs[i]] != f->sign_bias[ref]) {
                candidate.row = -candidate.row;
                candidate.col = -candidate.col;
            }
            offer_mv(list, count, candidate);
        }
    }
}

static unsigned mv_candidates(TileWork *w, const Vp9Block *b, unsigned size,
                              unsigned ref, int sub, Vp9Mv list[2])
{
    static const uint8_t adjacent_sub[4][2] = {{1,2},{1,3},{3,2},{3,3}};
    static const uint8_t mode_weight[14] = {9,9,9,9,9,9,9,9,9,9,0,0,3,1};
    static const uint8_t inter_ctx[19] = {2,3,4,1,3,0,0,0,0,5,5,0,5,0,0,0,0,0,6};
    Vp9 *s = w->s;
    const Vp9Frame *f = &s->frame;
    const Vp9Neighbor *adjacent[8] = {0};
    unsigned count = 0, mode_sum = 0;
    list[0] = list[1] = zero_mv;
    for (unsigned i = 0; i < 8; ++i) {
        int dr = mv_offset[size][i][0], dc = mv_offset[size][i][1];
        int r = (int)b->mi_row + dr, c = (int)b->mi_col + dc;
        if (r < 0 || r >= (int)f->mi_rows ||
            c < (int)w->tile->col_start || c >= (int)w->tile->col_end)
            continue;
        const Vp9Neighbor *n = neighbor(s, (unsigned)r, (unsigned)c);
        adjacent[i] = n;
        unsigned cell = 3;
        if (i < 2) {
            mode_sum += mode_weight[n->mode[3]];
            if (sub >= 0)
                cell = adjacent_sub[sub][dc == 0];
        }
        for (unsigned j = 0; j < 2; ++j) {
            if (n->ref[j] == ref) {
                offer_mv(list, &count, n->mv[cell][j]);
                break;
            }
        }
    }
    const Vp9Motion *prev = f->use_prev_mvs
        ? &s->prev_motion_sb[b->mi_row & 7][b->mi_col & 7] : 0;
    if (prev) {
        for (unsigned j = 0; j < 2; ++j) {
            if (prev->ref[j] == ref) {
                offer_mv(list, &count, prev->mv[j]);
                break;
            }
        }
    }
    for (unsigned i = 0; i < 8 && count < 2; ++i)
        if (adjacent[i])
            different_ref(f, list, &count, ref, adjacent[i]->ref, adjacent[i]->mv[3]);
    if (prev)
        different_ref(f, list, &count, ref, prev->ref, prev->mv);
    for (unsigned i = 0; i < 2; ++i)
        list[i] = clamp_mv(f, b, size, list[i], 128);
    return inter_ctx[mode_sum];
}

static int use_hp(Vp9Mv mv)
{
    return mv.row > -64 && mv.row < 64 && mv.col > -64 && mv.col < 64;
}

static Vp9Mv best_precision(const Vp9Frame *f, const Vp9Block *b, unsigned size,
                            Vp9Mv mv)
{
    if (!f->high_precision_mv || !use_hp(mv)) {
        mv.row = (mv.row / 2) * 2;
        mv.col = (mv.col / 2) * 2;
    }
    return clamp_mv(f, b, size, mv, (160 - 4) * 8);
}

static void sub8_candidates(TileWork *w, const Vp9Block *b, unsigned size,
                            unsigned sub, unsigned i, Vp9Mv out[2])
{
    Vp9Mv outside[2];
    mv_candidates(w, b, size, b->ref[i], (int)sub, outside);
    if (!sub) {
        out[0] = outside[0];
        out[1] = outside[1];
        return;
    }
    unsigned count = 1;
    out[0] = b->mv[sub <= 2 ? 0 : 2][i];
    if (sub == 3) {
        offer_mv(out, &count, b->mv[1][i]);
        offer_mv(out, &count, b->mv[0][i]);
    }
    offer_mv(out, &count, outside[0]);
    offer_mv(out, &count, outside[1]);
    if (count < 2)
        out[1] = zero_mv;
}

static int mv_component(TileWork *w, unsigned i, int hp)
{
    const Vp9Probs *p = &w->s->probs;
    unsigned sign = model_bit(w, &p->mv_sign[i]);
    unsigned class = read_tree(w, mv_class_tree, p->mv_class[i], 1);
    unsigned mag, whole;
    const uint8_t *frac_prob, *hp_prob;
    if (class == 0) {
        mag = 0;
        whole = model_bit(w, &p->mv_class0[i]);
        frac_prob = p->mv_class0_fr[i][whole];
        hp_prob = &p->mv_class0_hp[i];
    } else {
        mag = 2u << (class + 2);
        whole = 0;
        for (unsigned j = 0; j < class; ++j)
            whole |= model_bit(w, &p->mv_bits[i][j]) << j;
        frac_prob = p->mv_fr[i];
        hp_prob = &p->mv_hp[i];
    }
    unsigned frac = read_tree(w, mv_joint_tree, frac_prob, 1);
    unsigned eighth = 1;
    if (hp)
        eighth = model_bit(w, hp_prob);
    else if (w->s->frame.high_precision_mv)
        count_bit(w, hp_prob, eighth);
    int value = (int)(mag + (whole << 3) + (frac << 1) + eighth + 1);
    return sign ? -value : value;
}

static Vp9Mv read_mv(TileWork *w, Vp9Mv best, int hp)
{
    unsigned joint = read_tree(w, mv_joint_tree, w->s->probs.mv_joint, 1);
    int r = best.row, c = best.col;
    if (joint & 2)
        r += mv_component(w, 0, hp);
    if (joint & 1)
        c += mv_component(w, 1, hp);
    if (w->bits.status == VP9_OK && (r <= -16384 || r >= 16383 || c <= -16384 || c >= 16383)) {
        w->bits.status = VP9_SYNTAX;
        return zero_mv;
    }
    Vp9Mv mv = {(int16_t)r, (int16_t)c};
    return mv;
}

static void inter_modes(TileWork *w, Vp9Block *b, unsigned size,
                       const Vp9Neighbor *above, const Vp9Neighbor *left)
{
    const Vp9Frame *f = &w->s->frame;
    const Vp9Probs *p = &w->s->probs;
    block_refs(w, b, above, left);
    unsigned refs = 1 + (b->ref[1] != 0);
    unsigned mode_ctx = 0;
    Vp9Mv base[2][2], best[2];
    for (unsigned i = 0; i < refs; ++i) {
        unsigned ctx = mv_candidates(w, b, size, b->ref[i], -1, base[i]);
        if (i == 0)
            mode_ctx = ctx;
        for (unsigned j = 0; j < 2; ++j)
            base[i][j] = best_precision(f, b, size, base[i][j]);
        best[i] = base[i][0];
    }

    int force_zero = segment_feature(w->s, b, SEG_SKIP);
    unsigned mode = ZERO;
    if (force_zero && size < B8X8) {
        w->bits.status = VP9_SYNTAX;
        return;
    }
    if (!force_zero && size >= B8X8)
        mode = NEAREST + read_tree(w, inter_tree, p->inter_mode[mode_ctx], 1);

    b->filter = f->filter;
    if (f->filter == VP9_SWITCHABLE) {
        unsigned a = above && above->ref[0] ? above->filter : 3;
        unsigned l = left && left->ref[0] ? left->filter : 3;
        unsigned ctx = a == l || l == 3 ? a : a == 3 ? l : 3;
        b->filter = read_tree(w, filter_tree, p->filter[ctx], 1);
    }
    unsigned width = size < B8X8 ? 1u << log_w4[size] : 2;
    unsigned height = size < B8X8 ? 1u << log_h4[size] : 2;
    for (unsigned y = 0; y < 2; y += height) {
        for (unsigned x = 0; x < 2; x += width) {
            unsigned sub = y * 2 + x;
            if (size < B8X8)
                mode = NEAREST + read_tree(w, inter_tree, p->inter_mode[mode_ctx], 1);
            Vp9Mv mv[2] = {{0, 0}, {0, 0}};
            unsigned hp_mask = 0;
            for (unsigned i = 0; i < refs; ++i) {
                if (mode == NEW) {
                    int hp = f->high_precision_mv && use_hp(best[i]);
                    hp_mask |= (unsigned)hp << i;
                    mv[i] = read_mv(w, best[i], hp);
                } else if (mode == NEAREST || mode == NEAR) {
                    Vp9Mv near[2];
                    if (size < B8X8) {
                        sub8_candidates(w, b, size, sub, i, near);
                        mv[i] = near[mode - NEAREST];
                    } else {
                        mv[i] = base[i][mode - NEAREST];
                    }
                }
            }
            for (unsigned dy = 0; dy < height; ++dy) {
                for (unsigned dx = 0; dx < width; ++dx) {
                    unsigned cell = 2 * (y + dy) + x + dx;
                    b->y_mode[cell] = mode;
                    b->use_hp[cell] = hp_mask;
                    b->mv[cell][0] = mv[0];
                    b->mv[cell][1] = mv[1];
                }
            }
        }
    }
}

#ifndef VP9_RECORD_KERNEL
static unsigned coefficient_token(TileWork *w, const uint8_t p[3])
{
    if (!model_bit(w, p + 1))
        return 0;
    if (!model_bit(w, p + 2))
        return 1;
    unsigned model = (p[2] - 1u) >> 1;
    int node = 0;
    do {
        unsigned prob = vp9_pareto[model][node >> 1];
        if (!(p[2] & 1))
            prob = (prob + vp9_pareto[model + 1][node >> 1]) >> 1;
        node = token_suffix_tree[node + vp9_read_bool(&w->bits, prob)];
    } while (node > 0);
    return (unsigned)-node;
}

static int coefficient_value(TileWork *w, unsigned token)
{
    static const uint8_t category_bits[6] = {1, 2, 3, 4, 5, 14};
    static const uint8_t category_prob[6][14] = {
        {159},
        {165, 145},
        {173, 148, 140},
        {176, 155, 140, 135},
        {180, 157, 141, 134, 130},
        {254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129}
    };
    static const uint8_t base[11] = {0, 1, 2, 3, 4, 5, 7, 11, 19, 35, 67};
    unsigned extra = 0;
    if (token >= 5) {
        unsigned category = token - 5;
        for (unsigned i = 0; i < category_bits[category]; ++i)
            extra = (extra << 1) | vp9_read_bool(&w->bits, category_prob[category][i]);
    }
    int magnitude = (int)(base[token] + extra);
    return vp9_read_bool(&w->bits, 128) ? -magnitude : magnitude;
}

#endif

static inline unsigned dc_context(const TileWork *w, unsigned plane, unsigned x4,
                                  unsigned y4, unsigned step)
{
    const Vp9 *s = w->s;
    unsigned scale = plane ? 1u : 2u;
    unsigned mask = 8u * scale - 1u;
    unsigned lim_x = s->frame.mi_cols * scale;
    unsigned lim_y = s->frame.mi_rows * scale;
    const uint8_t *ab = s->above_nonzero[plane] + (x4 - s->above_origin * scale);
    const uint8_t *lf = w->left_nonzero[plane];
    unsigned a = 0, l = 0;
    unsigned nx = x4 + step <= lim_x ? step : (x4 < lim_x ? lim_x - x4 : 0u);
    unsigned ny = y4 + step <= lim_y ? step : (y4 < lim_y ? lim_y - y4 : 0u);
    for (unsigned i = 0; i < nx; ++i) a |= ab[i];
    for (unsigned i = 0; i < ny; ++i) l |= lf[(y4 + i) & mask];
    return a + l;
}

#ifdef VP9_RECORD_KERNEL
#include "../coefficients.h"
#else
static unsigned ac_context(const uint8_t *energy, unsigned pos, unsigned n,
                           unsigned tx_type)
{
    unsigned x = pos & (n - 1);
    if (pos < n || (x && tx_type == ADST_DCT))
        return energy[pos - 1];
    if (!x || tx_type == DCT_ADST)
        return energy[pos - n];
    return (1u + energy[pos - 1] + energy[pos - n]) >> 1;
}

static unsigned tokens(TileWork *w, const Vp9Block *b, unsigned plane, unsigned x4,
                       unsigned y4, unsigned tx, unsigned type)
{
    static const uint8_t band4[16] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5};
    static const uint8_t band_large[21] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
    static const uint8_t token_energy[11] = {0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5};
    unsigned n = 4u << tx;
    unsigned eob = n * n;
    const uint16_t *scan = vp9_scans[tx][type == ADST_ADST ? DCT_DCT : type];
    uint8_t energy[1024];
    unsigned c = 0, check_eob = 1;
    Vp9Token out;
    out.tile = w->index;
    out.plane = plane;
    out.x4 = x4;
    out.y4 = y4;
    out.tx_size = tx;
    out.tx_type = type;
    for (; c < eob && w->bits.status == VP9_OK; ++c) {
        unsigned pos = scan[c];
        unsigned band = !tx ? band4[c] : c < 21 ? band_large[c] : 5;
        unsigned ctx = c ? ac_context(energy, pos, n, type)
                         : dc_context(w, plane, x4, y4, 1u << tx);
        const uint8_t *p = w->s->probs.coef[tx][plane > 0][b->inter][band][ctx];
        out.scan_index = c;
        out.raster_position = pos;
        out.band = band;
        out.context = ctx;
        out.eob = check_eob && !model_bit(w, p);
        if (out.eob) {
            out.value = 0;
            if (w->emit)
                w->emit(w->user, VP9_EVENT_TOKEN, &out);
            break;
        }
        unsigned token = coefficient_token(w, p);
        energy[pos] = token_energy[token];
        out.value = token ? coefficient_value(w, token) : 0;
        if (token)
            ++w->tile->nonzero_tokens;
        if (w->emit)
            w->emit(w->user, VP9_EVENT_TOKEN, &out);
        check_eob = token != 0;
    }
    return c;
}

#endif

static unsigned residual(TileWork *w, const Vp9Block *b, unsigned size)
{
    static const uint8_t mode_transform[14] = {
        DCT_DCT, ADST_DCT, DCT_ADST, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST,
        DCT_ADST, ADST_DCT, ADST_ADST, DCT_DCT, DCT_DCT, DCT_DCT, DCT_DCT
    };
    const Vp9Frame *f = &w->s->frame;
    unsigned any = 0, dimensions = size < B8X8 ? B8X8 : size;
#ifdef VP9_RECORD_KERNEL
    if (b->inter && b->skip) {
        for (unsigned plane = 0; plane < 3; ++plane) {
            unsigned sub = plane != 0;
            unsigned scale = 2u >> sub;
            unsigned bw4 = 1u << (log_w4[dimensions] - sub);
            unsigned bh4 = 1u << (log_h4[dimensions] - sub);
            unsigned x0 = b->mi_col * scale, y0 = b->mi_row * scale;
            unsigned mask = 8u * scale - 1u;
            uint8_t *ab = w->s->above_nonzero[plane] + (x0 - w->s->above_origin * scale);
            uint8_t *lf = w->left_nonzero[plane];
            for (unsigned i = 0; i < bw4; ++i) ab[i] = 0;
            for (unsigned i = 0; i < bh4; ++i) lf[(y0 + i) & mask] = 0;
        }
        return 0;
    }
#endif
    for (unsigned plane = 0; plane < 3; ++plane) {
        unsigned sub = plane != 0;
        unsigned lw = log_w4[dimensions] - sub;
        unsigned lh = log_h4[dimensions] - sub;
        unsigned tx = vp9_min(b->tx_size, vp9_min(lw, lh));
        unsigned step = 1u << tx;
        unsigned scale = 2u >> sub;
        unsigned end_x = f->mi_cols * scale, end_y = f->mi_rows * scale;
        unsigned mask = 8u * scale - 1u;
        uint8_t *ab_plane = w->s->above_nonzero[plane];
        uint8_t *lf_plane = w->left_nonzero[plane];
        unsigned origin4 = w->s->above_origin * scale;
        for (unsigned y = 0; y < 1u << lh; y += step) {
            unsigned y4 = b->mi_row * scale + y;
            for (unsigned x = 0; x < 1u << lw; x += step) {
                unsigned x4 = b->mi_col * scale + x;
                unsigned nonzero = 0;
                if (x4 < end_x && y4 < end_y) {
                    unsigned type = DCT_DCT;
                    if (!plane && !b->inter && !f->lossless && tx < 3) {
                        unsigned mode = b->y_mode[size < B8X8 ? 2 * y + x : 3];
                        type = mode_transform[mode];
                    }
                    unsigned eob = b->skip ? 0 : tokens(w, b, plane, x4, y4, tx, type);
                    nonzero = eob != 0;
                    any |= nonzero;
#ifdef VP9_RECORD_KERNEL
                    if (w->bits.status == VP9_OK)
                        record_transform_direct((FrameWork *)w->user, b, plane, x4, y4, eob, tx, type);
#else
                    if (w->emit && w->bits.status == VP9_OK) {
                        Vp9Transform out = {w->index, plane, x4, y4, eob, tx, type};
                        w->emit(w->user, VP9_EVENT_TRANSFORM, &out);
                    }
#endif
                }
                for (unsigned i = 0; i < step; ++i) {
                    ab_plane[x4 - origin4 + i] = nonzero;
                    lf_plane[(y4 + i) & mask] = nonzero;
                }
            }
        }
    }
    return any;
}

static __attribute__((noinline)) void copy_neighbor(Vp9Neighbor *dst, const Vp9Neighbor *src)
{
    uint16_t *d = (uint16_t *)dst;
    const uint16_t *s = (const uint16_t *)src;
    if (!(((uintptr_t)d | (uintptr_t)s) & 3u)) {
        uint32_t *d32 = (uint32_t *)d;
        const uint32_t *s32 = (const uint32_t *)s;
        for (unsigned i = 0; i < 10; ++i) d32[i] = s32[i];
        d[20] = s[20];
    } else if ((((uintptr_t)d ^ (uintptr_t)s) & 3u) == 0) {
        d[0] = s[0];
        uint32_t *d32 = (uint32_t *)(d + 1);
        const uint32_t *s32 = (const uint32_t *)(s + 1);
        for (unsigned i = 0; i < 10; ++i) d32[i] = s32[i];
    } else {
        for (unsigned i = 0; i < 21; ++i) d[i] = s[i];
    }
}

static void store_block(TileWork *w, const Vp9Block *b, unsigned bw, unsigned bh,
                        unsigned skip)
{
    Vp9 *s = w->s;
    const Vp9Frame *f = &s->frame;
    unsigned r = b->mi_row, c = b->mi_col;
    unsigned width = vp9_min(bw, f->mi_cols - c);
    unsigned height = vp9_min(bh, f->mi_rows - r);
    Vp9Neighbor tmpl;
    vp9_copy(tmpl.mv, b->mv, sizeof(tmpl.mv));
    vp9_copy(tmpl.mode, b->y_mode, sizeof(tmpl.mode));
    tmpl.ref[0] = b->ref[0];
    tmpl.ref[1] = b->ref[1];
    tmpl.tx = b->tx_size;
    tmpl.skip = skip;
    tmpl.filter = b->filter;
    Vp9Motion mtmpl;
    mtmpl.ref[0] = b->ref[0];
    mtmpl.ref[1] = b->ref[1];
    mtmpl.mv[0] = b->mv[3][0];
    mtmpl.mv[1] = b->mv[3][1];
    unsigned r0 = r - s->sb_row, c0 = c + 3 - s->sb_col;
    unsigned do_seg = f->seg_enabled && f->seg_update_map;
    uint8_t seg = b->segment;
    for (unsigned y = 0; y < height; ++y) {
        Vp9Neighbor *nrow = &s->sb_neighbors[r0 + y][c0];
        Vp9Motion *mrow = &s->cur_motion_sb[(r + y) & 7][c & 7];
        uint8_t *srow = &s->cur_seg_sb[(r + y) & 7][c & 7];
        for (unsigned x = 0; x < width; ++x) {
            copy_neighbor(&nrow[x], &tmpl);
            mrow[x] = mtmpl;
            if (do_seg) srow[x] = seg;
        }
    }
}

static void decode_block(TileWork *w, unsigned r, unsigned c, unsigned size)
{
    Vp9 *s = w->s;
    Vp9Block b;
    vp9_zero(&b, sizeof(b));
    b.tile = w->index;
    b.mi_row = r;
    b.mi_col = c;
    b.width = 4u << log_w4[size];
    b.height = 4u << log_h4[size];
    const Vp9Neighbor *a = r ? neighbor(s, r - 1, c) : 0;
    const Vp9Neighbor *l = c > w->tile->col_start ? neighbor(s, r, c - 1) : 0;
    unsigned bw = mi_extent(log_w4[size]), bh = mi_extent(log_h4[size]);
    b.segment = read_segment(w, &b, bw, bh);
    unsigned skip_ctx = (a ? a->skip : 0) + (l ? l->skip : 0);
    b.skip = segment_feature(s, &b, SEG_SKIP) || model_bit(w, &s->probs.skip[skip_ctx]);
    if (!s->frame.intra) {
        b.inter = segment_feature(s, &b, SEG_REF)
                ? s->pending_params.feature[b.segment][SEG_REF] != VP9_INTRA
                : model_bit(w, &s->probs.is_inter[inter_context(a, l)]);
    }
    unsigned max_tx = vp9_min(vp9_min(log_w4[size], log_h4[size]), 3);
    b.tx_size = tx_size(w, max_tx, !b.skip || !b.inter, a, l);
    if (b.inter)
        inter_modes(w, &b, size, a, l);
    else
        intra_modes(w, &b, size, a, l);
    if (w->bits.status != VP9_OK)
        return;
    ++w->tile->blocks;
    if (w->emit)
        w->emit(w->user, VP9_EVENT_BLOCK, &b);
    unsigned any = residual(w, &b, size);
    store_block(w, &b, bw, bh, b.skip || (b.inter && size >= B8X8 && !any));
}

static unsigned read_partition(TileWork *w, const uint8_t *p, int rows, int cols)
{
    int adapt = !w->s->frame.intra;
    if (rows && cols)
        return read_tree(w, partition_tree, p, adapt);
    unsigned part = PART_SPLIT;
    if (cols && !vp9_read_bool(&w->bits, p[1]))
        part = PART_HORZ;
    if (rows && !vp9_read_bool(&w->bits, p[2]))
        part = PART_VERT;
    if (adapt) {
        /* Edge symbols still contribute to their full partition tree path. */
        count_bit(w, p, 1);
        count_bit(w, p + 1, part != PART_HORZ);
        if (part != PART_HORZ)
            count_bit(w, p + 2, part != PART_VERT);
    }
    return part;
}

static void decode_partition(TileWork *w, unsigned r, unsigned c, unsigned log_size)
{
    Vp9 *s = w->s;
    if (w->bits.status != VP9_OK || r >= s->frame.mi_rows || c >= s->frame.mi_cols)
        return;
    unsigned count = 1u << log_size, half = count >> 1;
    unsigned left_index = r & 7;
    unsigned above = 0, left = 0;
    for (unsigned i = 0; i < count; ++i) {
        above |= s->above_partition[c - s->above_origin + i];
        left |= w->left_partition[left_index + i];
    }
    unsigned mask = 1u << (3 - log_size);
    unsigned ctx = 4 * log_size + 2 * ((left & mask) != 0) + ((above & mask) != 0);
    int rows = r + half < s->frame.mi_rows, cols = c + half < s->frame.mi_cols;
    const uint8_t *p = s->frame.intra ? vp9_intra_partition[ctx] : s->probs.partition[ctx];
    unsigned part = read_partition(w, p, rows, cols);
    unsigned size = B8X8 + 3 * log_size - part;
    if (w->emit) {
        Vp9Partition out = {w->index, r, c, log_size, part};
        w->emit(w->user, VP9_EVENT_PARTITION, &out);
    }
    if (log_size == 0 || part == PART_NONE) {
        decode_block(w, r, c, size);
    } else if (part == PART_HORZ) {
        decode_block(w, r, c, size);
        if (rows && w->bits.status == VP9_OK)
            decode_block(w, r + half, c, size);
    } else if (part == PART_VERT) {
        decode_block(w, r, c, size);
        if (cols && w->bits.status == VP9_OK)
            decode_block(w, r, c + half, size);
    } else {
        decode_partition(w, r, c, log_size - 1);
        decode_partition(w, r, c + half, log_size - 1);
        decode_partition(w, r + half, c, log_size - 1);
        decode_partition(w, r + half, c + half, log_size - 1);
    }
    if (!log_size || part != PART_SPLIT) {
        for (unsigned i = 0; i < count; ++i) {
            s->above_partition[c - s->above_origin + i] = 15u >> log_w4[size];
            w->left_partition[left_index + i] = 15u >> log_h4[size];
        }
    }
}

Vp9Status vp9_decode_tile(Vp9 *s, unsigned index, Vp9Emit emit, void *user)
{
    if (!s->active || index >= s->tile_count)
        return VP9_ORDER;
    unsigned columns = 1u << s->frame.tile_cols_log2;
    Vp9Tile *t = &s->tiles[index];
    if (t->status != VP9_PENDING ||
        (index >= columns && s->tiles[index - columns].status != VP9_OK))
        return VP9_ORDER;

    TileWork w;
    w.s = s;
    w.tile = t;
    w.index = index;
    w.emit = emit;
    w.user = user;
    w.counts = s->frame.parallel ? 0 : &s->counts;
    Vp9Status init = s->input ? vp9_bool_init_stream(&w.bits, s->input, t->offset, t->size)
                              : vp9_bool_init(&w.bits, t->buf, t->size);
    if (init == VP9_OK) {
        unsigned sb_cols = (s->frame.mi_cols + 7) >> 3;
        s->above_origin = t->col_start;
        if (t->row_start == 0) {
            vp9_zero(s->above, sizeof(s->above));
            vp9_zero(s->above_partition, sizeof(s->above_partition));
            vp9_zero(s->above_seg, sizeof(s->above_seg));
            vp9_zero(s->above_nonzero, sizeof(s->above_nonzero));
        }
        for (unsigned r = t->row_start; r < t->row_end && w.bits.status == VP9_OK; r += 8) {
            vp9_zero(w.left_partition, sizeof(w.left_partition));
            vp9_zero(w.left_seg, sizeof(w.left_seg));
            vp9_zero(w.left_nonzero, sizeof(w.left_nonzero));
            for (unsigned c = t->col_start; c < t->col_end && w.bits.status == VP9_OK; c += 8) {
                s->sb_row = r;
                s->sb_col = c;
                unsigned sb_id = (r >> 3) * sb_cols + (c >> 3);
                if (s->motion_io && s->motion_io->load_sb)
                    s->motion_io->load_sb(s->motion_io->user, s, sb_id);
                decode_partition(&w, r, c, 3);
                if (w.bits.status != VP9_OK)
                    break;
                if (s->motion_io && s->motion_io->store_sb)
                    s->motion_io->store_sb(s->motion_io->user, s, sb_id);
                for (unsigned k = 0; k < 3; ++k) {
                    for (unsigned j = 0; j < 3; ++j)
                        copy_neighbor(&s->above_left[k][j], &s->above[k][c - s->above_origin + 5 + j]);
                    for (unsigned j = 0; j < 8; ++j)
                        copy_neighbor(&s->above[k][c - s->above_origin + j], &s->sb_neighbors[5 + k][3 + j]);
                }
                for (unsigned y = 0; y < 8; ++y)
                    for (unsigned j = 0; j < 3; ++j)
                        copy_neighbor(&s->sb_neighbors[y][j], &s->sb_neighbors[y][8 + j]);
            }
        }
    }
    t->bools = w.bits.calls;
    t->status = vp9_bool_exit(&w.bits, &t->padding_bits);
    t->nonzero_padding_bits = w.bits.nonzero_padding_bits;
    uint32_t unread = (w.bits.limit - w.bits.cursor) + (uint32_t)(w.bits.end - w.bits.next);
    t->consumed = t->size - unread;
    return t->status;
}
