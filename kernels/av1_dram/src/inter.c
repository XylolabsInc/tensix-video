// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "tile_internal.h"
#include "inter_warp.h"

/* Motion-vector contexts required by entropy syntax. */
enum { NEIGHBOR_WEIGHT = 640, MV_STACK = 8 };

typedef struct { int y, x; } Vector;
typedef struct { Vector mv[2]; unsigned weight; } Candidate;
typedef struct {
    Candidate item[MV_STACK];
    Vector global[2];
    unsigned n, nnew, found, new_ctx, zero_ctx, ref_ctx, lists;
} Stack;

static int magnitude(int x) { return x < 0 ? -x : x; }
static unsigned compound(const Av1Mi *m) { return m->ref[1] >= REF_LAST && m->ref[1] <= REF_ALT; }
static unsigned backward(unsigned ref) { return ref >= REF_BWD && ref <= REF_ALT; }
static unsigned compare_counts(unsigned a, unsigned b) { return a < b ? 0 : a == b ? 1 : 2; }

static int distance(const Tile *s, unsigned a, unsigned b) {
    unsigned bits = s->parser->seq.hint_bits;
    if (!bits) return 0;
    unsigned sign = 1u << (bits - 1);
    return (int)((a - b) & (sign - 1)) - (int)((a - b) & sign);
}

static unsigned order(const Tile *s, unsigned ref) {
    return s->parser->ref[s->f->refs[ref - 1]].order_hint;
}

static int rounded(int64_t value, unsigned n) {
    int64_t mag = value < 0 ? -value : value;
    int scaled = (int)((mag + (INT64_C(1) << (n - 1))) >> n);
    return value < 0 ? -scaled : scaled;
}

static Vector lower_precision(const Tile *s, Vector mv) {
    if (!s->f->high_precision) {
        if (s->f->integer_mv) {
            mv.y = ((magnitude(mv.y) + 3) & ~7) * (mv.y < 0 ? -1 : 1);
            mv.x = ((magnitude(mv.x) + 3) & ~7) * (mv.x < 0 ? -1 : 1);
        } else {
            mv.y = mv.y / 2 * 2;
            mv.x = mv.x / 2 * 2;
        }
    }
    return mv;
}

static Vector project_mv(const Av1Motion *src, int numerator, unsigned denominator) {
    int inv = 16384 / (int)denominator;
    int factor = av1_clip(numerator, -31, 31) * inv;
    Vector mv = {
        av1_clip(rounded((int64_t)src->mv[0] * factor, 14), -16383, 16383),
        av1_clip(rounded((int64_t)src->mv[1] * factor, 14), -16383, 16383)
    };
    return mv;
}

static unsigned project_reference(Tile *s, unsigned ref, int dst_sign) {
    unsigned slot = s->f->refs[ref - 1];
    Av1TileState *state = s->state;
    const Av1Ref *r = &s->parser->ref[slot];
    if (!valid_reference(s, slot) || r->type == AV1_KEY || r->type == AV1_INTRA_ONLY ||
        state->ref_cols[slot] != s->f->mi_cols || state->ref_rows[slot] != s->f->mi_rows)
        return 0;
    int w = s->f->mi_cols / 2, h = s->f->mi_rows / 2;
    int from = distance(s, order(s, ref), s->f->order_hint);
    if (magnitude(from) > 31) return 1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            Av1Motion saved = history_motion(state->history_slot[slot], y * w + x, false);
            const Av1Motion *entry = &saved;
            if (!entry->reference) continue;
            int denominator = distance(s, order(s, ref), state->ref_hints[slot][entry->reference]);
            if (denominator < 1 || denominator > 31) continue;
            Vector mv = project_mv(entry, from * dst_sign, (unsigned)denominator);
            int sy = y + dst_sign * (mv.y / 64), sx = x + dst_sign * (mv.x / 64);
            int by = y & ~7, bx = x & ~7;
            if (sy < 0 || sy >= h || sx < 0 || sx >= w || sy < by || sy >= by + 8 ||
                sx < bx - 8 || sx >= bx + 16) continue;
            Av1Motion *dst = &projected_motion(sy * w + sx, true);
            *dst = *entry;
            dst->reference = (uint8_t)denominator;
        }
    }
    return 1;
}

void av1_project_motion(Tile *s) {
    Av1TileState *state = s->state;
    store::zero(Pixels{store::arg(store::projected)}, 8u * (s->f->mi_rows / 2) * (s->f->mi_cols / 2));
    unsigned last_slot = s->f->refs[0];
    if (valid_reference(s, last_slot) && state->ref_hints[last_slot][REF_ALT] != order(s, REF_GOLD))
        project_reference(s, REF_LAST, -1);
    int stamps = 1;
    for (unsigned ref = REF_BWD; ref <= REF_ALT && stamps >= 0; ++ref) {
        if (distance(s, order(s, ref), s->f->order_hint) > 0)
            stamps -= (int)project_reference(s, ref, 1);
    }
    if (stamps >= 0) project_reference(s, REF_LAST2, -1);
}

void av1_save_motion(Tile *s, unsigned slot) {
    Av1TileState *st = s->state;
    int back[8] = {0};
    for (unsigned ref = REF_LAST; ref <= REF_ALT; ++ref) {
        unsigned hint = intra_frame(s) ? 0 : order(s, ref);
        st->ref_hints[slot][ref] = (uint8_t)hint;
        back[ref] = distance(s, hint, s->f->order_hint) < 0;
    }
    unsigned stride = s->f->mi_cols / 2;
    for (unsigned y = 1; y < s->f->mi_rows; y += 2) {
        for (unsigned x = 1; x < s->f->mi_cols; x += 2) {
            const Av1Mi mode = *cell(s, y, x);
            Av1Motion *entry = &history_motion(st->history_slot[slot], (y / 2) * stride + x / 2, true);
            entry->mv[0] = entry->mv[1] = 0;
            entry->reference = 0;
            const Av1Mi *m = &mode;
            if (!m->inter || intra_frame(s)) continue;
            for (unsigned list = 0; list < 2; ++list) {
                unsigned ref = m->ref[list];
                if (ref > REF_ALT || !back[ref] ||
                    magnitude(m->mv[list][0]) > 4095 || magnitude(m->mv[list][1]) > 4095) continue;
                entry->mv[0] = m->mv[list][0];
                entry->mv[1] = m->mv[list][1];
                entry->reference = (uint8_t)ref;
            }
        }
    }
}

static void ref_counts(const Block *b, unsigned *counts) {
    const Av1Mi *neighbor[2] = {b->above, b->left};
    for (unsigned side = 0; side < 2; ++side) {
        if (!neighbor[side]) continue;
        for (unsigned list = 0; list < 2; ++list) {
            unsigned ref = neighbor[side]->ref[list];
            if (ref <= REF_ALT) ++counts[ref];
        }
    }
}

static unsigned comp_context(const Block *b) {
    const Av1Mi *u = b->above, *l = b->left;
    if (!u && !l) return 1;
    if (!u || !l) {
        const Av1Mi *m = u ? u : l;
        return compound(m) ? 3 : backward(m->ref[0]);
    }
    unsigned uc = compound(u), lc = compound(l);
    if (uc && lc) return 4;
    if (!uc && !lc) return backward(u->ref[0]) ^ backward(l->ref[0]);
    unsigned ref = uc ? l->ref[0] : u->ref[0];
    return 2 + (ref == REF_INTRA || backward(ref));
}

static unsigned comp_ref_context(const Block *b) {
    const Av1Mi *u = b->above, *l = b->left;
    unsigned uc = u && compound(u), lc = l && compound(l);
    unsigned uu = uc && backward(u->ref[0]) == backward(u->ref[1]);
    unsigned lu = lc && backward(l->ref[0]) == backward(l->ref[1]);
    if (u && u->ref[0] && l && l->ref[0]) {
        unsigned same = backward(u->ref[0]) == backward(l->ref[0]);
        if (!uc && !lc) return 1 + 2 * same;
        if (!uc || !lc) return uu || lu ? 3 + same : 1;
        if (!uu && !lu) return 0;
        if (!uu || !lu) return 2;
        return 3 + ((u->ref[0] == REF_BWD) == (l->ref[0] == REF_BWD));
    }
    if (u && l) return uc ? 1 + 2 * uu : lc ? 1 + 2 * lu : 2;
    return uc ? 4 * uu : lc ? 4 * lu : 2;
}

static void read_refs(Tile *s, Block *b) {
    uint8_t *ref = b->mode.ref;
    if (b->mode.skip_mode) {
        ref[0] = s->f->skip_refs[0];
        ref[1] = s->f->skip_refs[1];
        return;
    }
    if (feature(s, b, 5) || feature(s, b, 6) || feature(s, b, 7)) {
        ref[0] = feature(s, b, 5) ? (uint8_t)s->f->segments.value[b->mode.segment][5] : REF_LAST;
        return;
    }
    Av1ModeCdf *cdf = &s->cdf->mode;
    unsigned co = s->f->ref_select && av1_min(b->bw, b->bh) >= 2 &&
                  symbol(s, cdf->Comp_Mode[comp_context(b)], 2);
    unsigned counts[8] = {0};
    ref_counts(b, counts);
    unsigned last12 = counts[REF_LAST] + counts[REF_LAST2], last34 = counts[REF_LAST3] + counts[REF_GOLD];
    unsigned bwd2 = counts[REF_BWD] + counts[REF_ALT2], alt = counts[REF_ALT];
    unsigned dir = compare_counts(last12 + last34, bwd2 + alt);
    unsigned fwds = compare_counts(last12, last34);
    unsigned fw1 = compare_counts(counts[REF_LAST], counts[REF_LAST2]);
    unsigned fw2 = compare_counts(counts[REF_LAST3], counts[REF_GOLD]);
    unsigned bws = compare_counts(bwd2, alt);
    unsigned bw1 = compare_counts(counts[REF_BWD], counts[REF_ALT2]);
    if (!co) {
        if (symbol(s, cdf->Single_Ref[dir][0], 2))
            ref[0] = symbol(s, cdf->Single_Ref[bws][1], 2) ?
                     REF_ALT : REF_BWD + symbol(s, cdf->Single_Ref[bw1][5], 2);
        else
            ref[0] = symbol(s, cdf->Single_Ref[fwds][2], 2) ?
                     REF_LAST3 + symbol(s, cdf->Single_Ref[fw2][4], 2) :
                     REF_LAST + symbol(s, cdf->Single_Ref[fw1][3], 2);
    } else if (symbol(s, cdf->Comp_Ref_Type[comp_ref_context(b)], 2) == 0) {
        if (symbol(s, cdf->Uni_Comp_Ref[dir][0], 2)) {
            ref[0] = REF_BWD;
            ref[1] = REF_ALT;
        } else {
            ref[0] = REF_LAST;
            unsigned ctx = compare_counts(counts[REF_LAST2], last34);
            ref[1] = symbol(s, cdf->Uni_Comp_Ref[ctx][1], 2) ?
                     REF_LAST3 + symbol(s, cdf->Uni_Comp_Ref[fw2][2], 2) : REF_LAST2;
        }
    } else {
        ref[0] = symbol(s, cdf->Comp_Ref[fwds][0], 2) ?
                 REF_LAST3 + symbol(s, cdf->Comp_Ref[fw2][2], 2) :
                 REF_LAST + symbol(s, cdf->Comp_Ref[fw1][1], 2);
        ref[1] = symbol(s, cdf->Comp_Bwd_Ref[bws][0], 2) ?
                 REF_ALT : REF_BWD + symbol(s, cdf->Comp_Bwd_Ref[bw1][1], 2);
    }
}

static const Av1Mi *neighbor(Tile *s, int row, int col) {
    if (row < (int)s->row0 || col < (int)s->col0 || row >= (int)s->row1 || col >= (int)s->col1)
        return NULL;
    return cell(s, (unsigned)row, (unsigned)col);
}

static Vector vector_from(const Av1Mi *m, unsigned list) {
    Vector mv = {m->mv[list][0], m->mv[list][1]};
    return mv;
}

static unsigned equal(Vector a, Vector b) { return a.x == b.x && a.y == b.y; }

static Vector global_mv(const Tile *s, const Block *b, unsigned ref) {
    Vector mv = {0, 0};
    if (!ref || ref > REF_ALT) return mv;
    unsigned type = s->f->gm_type[ref - 1];
    const int32_t *gm = s->f->gm[ref - 1];
    if (type == 1) {
        mv.y = gm[0] >> 13;
        mv.x = gm[1] >> 13;
    } else if (type > 1) {
        int x = (int)(b->col * 4 + b->bw * 2 - 1), y = (int)(b->row * 4 + b->bh * 2 - 1);
        int64_t xc = (int64_t)(gm[2] - 65536) * x + (int64_t)gm[3] * y + gm[0];
        int64_t yc = (int64_t)gm[4] * x + (int64_t)(gm[5] - 65536) * y + gm[1];
        mv.y = s->f->high_precision ? rounded(yc, 13) : 2 * rounded(yc, 14);
        mv.x = s->f->high_precision ? rounded(xc, 13) : 2 * rounded(xc, 14);
    }
    return lower_precision(s, mv);
}

static unsigned new_mode(unsigned y) {
    return y == MODE_NEW || y == MODE_NNEW || y == MODE_NEWN ||
           y == MODE_NEARNEW || y == MODE_NEWNEAR || y == MODE_NEWNEW;
}

static void stack_add(Stack *st, Vector first, Vector second, unsigned weight) {
    for (unsigned i = 0; i < st->n; ++i) {
        Candidate *c = &st->item[i];
        if (equal(c->mv[0], first) && (st->lists == 1 || equal(c->mv[1], second))) {
            c->weight += weight;
            return;
        }
    }
    if (st->n < MV_STACK) {
        Candidate *c = &st->item[st->n++];
        c->mv[0] = first;
        c->mv[1] = second;
        c->weight = weight;
    }
}

static void spatial_candidate(Tile *s, const Block *b, Stack *st, const Av1Mi *m, unsigned weight) {
    if (!m || !m->inter) return;
    if (st->lists == 2 && (m->ref[0] != b->mode.ref[0] || m->ref[1] != b->mode.ref[1])) return;
    for (unsigned i = 0; i < 2; ++i) {
        unsigned ref = b->mode.ref[0];
        if (m->ref[i] != ref) continue;
        Vector a = vector_from(m, i), z = {0, 0};
        unsigned global = m->mode == MODE_GLOBAL || m->mode == MODE_GLOBALGLOBAL;
        if (global && ref && s->f->gm_type[ref - 1] > 1 &&
            (st->lists == 2 || av1_min(bwidth(s, m->block_size), bheight(s, m->block_size)) >= 2))
            a = st->global[0];
        if (st->lists == 2) {
            z = m->mode == MODE_GLOBALGLOBAL && s->f->gm_type[b->mode.ref[1] - 1] > 1 ?
                st->global[1] : vector_from(m, 1);
        }
        stack_add(st, lower_precision(s, a), lower_precision(s, z), weight);
        st->nnew += new_mode(m->mode);
        st->found = 1;
        if (st->lists == 2) break;
    }
}

static void scan(Tile *s, const Block *b, Stack *st, unsigned horizontal, int offset) {
    int row = (int)b->row, col = (int)b->col;
    unsigned span = horizontal ? b->bw : b->bh;
    unsigned end = av1_min(16, av1_min(span, horizontal ? s->col1 - b->col : s->row1 - b->row));
    unsigned remote = offset < -1;
    if (horizontal) {
        row += offset + (remote ? row & 1 : 0);
        if (remote) col += 1 - (col & 1);
    } else {
        col += offset + (remote ? col & 1 : 0);
        if (remote) row += 1 - (row & 1);
    }
    for (unsigned i = 0; i < end;) {
        const Av1Mi *m = neighbor(s, row + (horizontal ? 0 : (int)i), col + (horizontal ? (int)i : 0));
        if (!m) break;
        unsigned step = av1_min(span, horizontal ? bwidth(s, m->block_size) : bheight(s, m->block_size));
        step = av1_max(step, span >= 16 ? 4 : remote ? 2 : 1);
        spatial_candidate(s, b, st, m, 2 * step);
        i += step;
    }
}

static void temporal_sample(Tile *s, const Block *b, Stack *st, int dy, int dx) {
    int row = ((int)b->row + dy) | 1, col = ((int)b->col + dx) | 1;
    if (!neighbor(s, row, col)) return;
    unsigned origin = !dy && !dx;
    const Av1Motion *in = &projected_motion((unsigned)(row / 2) * (s->f->mi_cols / 2) + (unsigned)(col / 2), false);
    if (origin) st->zero_ctx = 1;
    if (!in->reference) return;
    Vector v[2] = {{0, 0}, {0, 0}};
    unsigned far = 0;
    for (unsigned i = 0; i < st->lists; ++i) {
        int to = distance(s, s->f->order_hint, order(s, b->mode.ref[i]));
        v[i] = lower_precision(s, project_mv(in, to, in->reference));
        far |= magnitude(v[i].y - st->global[i].y) >= 16 || magnitude(v[i].x - st->global[i].x) >= 16;
    }
    if (origin) st->zero_ctx = far;
    stack_add(st, v[0], v[1], 2);
}

static void temporal_scan(Tile *s, const Block *b, Stack *st) {
    for (unsigned y = 0; y < av1_min(b->bh, 16); y += b->bh >= 16 ? 4 : 2)
        for (unsigned x = 0; x < av1_min(b->bw, 16); x += b->bw >= 16 ? 4 : 2)
            temporal_sample(s, b, st, (int)y, (int)x);
    if (av1_min(b->bw, b->bh) < 2 || av1_max(b->bw, b->bh) >= 16) return;
    int dx[3] = {-2, (int)b->bw, (int)b->bw};
    int dy[3] = {(int)b->bh, (int)b->bh, (int)b->bh - 2};
    for (unsigned i = 0; i < 3; ++i) {
        int x = (int)(b->col & 15) + dx[i], y = (int)(b->row & 15) + dy[i];
        if (x >= 0 && x < 16 && y >= 0 && y < 16) temporal_sample(s, b, st, dy[i], dx[i]);
    }
}

static void sort_span(Stack *st, unsigned first, unsigned end) {
    for (unsigned i = first + 1; i < end; ++i) {
        Candidate save = st->item[i];
        unsigned j = i;
        while (j > first && st->item[j - 1].weight < save.weight) {
            st->item[j] = st->item[j - 1];
            --j;
        }
        st->item[j] = save;
    }
}

static void extend_stack(Tile *s, const Block *b, Stack *st) {
    Vector matching[2][2], alternative[2][2];
    unsigned count[2] = {0}, alt[2] = {0};
    unsigned span = av1_min(16, av1_min(av1_min(b->bw, b->bh), av1_min(s->row1 - b->row, s->col1 - b->col)));
    const Vector zero = {0, 0};
    for (unsigned side = 0; side < 2 && st->n < 2; ++side) {
        for (unsigned i = 0; i < span && st->n < 2;) {
            const Av1Mi *m = neighbor(s, (int)b->row + (side ? (int)i : -1),
                                         (int)b->col + (side ? -1 : (int)i));
            if (!m) break;
            i += side ? bheight(s, m->block_size) : bwidth(s, m->block_size);
            for (unsigned mi = 0; mi < 2; ++mi) {
                unsigned ref = m->ref[mi];
                if (ref < REF_LAST || ref > REF_ALT) continue;
                for (unsigned list = 0; list < st->lists; ++list) {
                    unsigned target = b->mode.ref[list];
                    if (!target) continue;
                    Vector v = vector_from(m, mi);
                    if (st->lists == 2 && ref == target && count[list] < 2) {
                        matching[list][count[list]++] = v;
                        continue;
                    }
                    if ((distance(s, order(s, ref), s->f->order_hint) > 0) !=
                        (distance(s, order(s, target), s->f->order_hint) > 0)) {
                        v.y = -v.y;
                        v.x = -v.x;
                    }
                    if (st->lists == 1) {
                        unsigned i0 = st->n;
                        stack_add(st, v, zero, 2);
                        if (i0 == st->n) {
                            for (unsigned j = 0; j < st->n; ++j)
                                if (equal(st->item[j].mv[0], v)) st->item[j].weight -= 2;
                        }
                    } else if (alt[list] < 2) {
                        alternative[list][alt[list]++] = v;
                    }
                }
            }
        }
    }
    if (st->lists == 1) {
        for (unsigned i = st->n; i < 2; ++i) st->item[i].mv[0] = st->global[0];
    } else {
        Candidate extras[2];
        for (unsigned i = 0; i < 2; ++i) {
            for (unsigned l = 0; l < 2; ++l) {
                extras[i].mv[l] = i < count[l] ? matching[l][i] :
                                  i - count[l] < alt[l] ? alternative[l][i - count[l]] : st->global[l];
            }
            extras[i].weight = 2;
        }
        if (st->n == 1) {
            unsigned same = equal(st->item[0].mv[0], extras[0].mv[0]) &&
                            equal(st->item[0].mv[1], extras[0].mv[1]);
            st->item[st->n++] = extras[same];
        } else {
            st->item[st->n++] = extras[0];
            st->item[st->n++] = extras[1];
        }
    }
}

static void mv_stack(Tile *s, const Block *b, Stack *st) {
    av1_zero(st, sizeof(*st));
    st->lists = 1 + compound(&b->mode);
    if (!b->intrabc)
        for (unsigned i = 0; i < st->lists; ++i) st->global[i] = global_mv(s, b, b->mode.ref[i]);
    scan(s, b, st, 1, -1);
    unsigned up = st->found;
    st->found = 0;
    scan(s, b, st, 0, -1);
    unsigned left = st->found;
    st->found = 0;
    int row = (int)b->row, col = (int)b->col;
    if (av1_max(b->bw, b->bh) <= 16)
        spatial_candidate(s, b, st, neighbor(s, row - 1, col + (int)b->bw), 4);
    up |= st->found;
    unsigned close = up + left, nearest = st->n, fresh = st->nnew;
    for (unsigned i = 0; i < nearest; ++i) st->item[i].weight += NEIGHBOR_WEIGHT;
    if (s->f->ref_mvs && !b->intrabc) temporal_scan(s, b, st);
    st->found = 0;
    spatial_candidate(s, b, st, neighbor(s, row - 1, col - 1), 4);
    up |= st->found;
    st->found = 0;
    scan(s, b, st, 1, -3);
    up |= st->found;
    st->found = 0;
    scan(s, b, st, 0, -3);
    left |= st->found;
    st->found = 0;
    if (b->bh > 1) scan(s, b, st, 1, -5);
    up |= st->found;
    st->found = 0;
    if (b->bw > 1) scan(s, b, st, 0, -5);
    left |= st->found;
    unsigned total = up + left;
    sort_span(st, 0, nearest);
    sort_span(st, nearest, st->n);
    if (st->n < 2) extend_stack(s, b, st);
    st->new_ctx = close ? 2 * close + 1 - (fresh != 0) : av1_min(total, 1);
    st->ref_ctx = close == 2 ? 5 : 2 * close + total;
    for (unsigned i = 0; i < st->n; ++i) {
        for (unsigned l = 0; l < st->lists; ++l) {
            Vector *mv = &st->item[i].mv[l];
            mv->y = av1_clip(mv->y, -32 * (row + (int)b->bh) - 128, 32 * ((int)s->f->mi_rows - row) + 128);
            mv->x = av1_clip(mv->x, -32 * (col + (int)b->bw) - 128, 32 * ((int)s->f->mi_cols - col) + 128);
        }
    }
}

static int mv_component(Tile *s, unsigned kind, unsigned axis) {
    Av1Cdfs *cdf = s->cdf;
    unsigned neg = symbol(s, cdf->mv_sign[kind][axis], 2);
    unsigned cls = symbol(s, cdf->mv_class[kind][axis], 11);
    unsigned d = 0, mag = 0;
    if (cls) {
        for (unsigned i = 0; i < cls; ++i) d |= symbol(s, cdf->mv_bit[kind][axis][i], 2) << i;
        mag = 1u << (cls + 3);
    } else {
        d = symbol(s, cdf->mv_class0_bit[kind][axis], 2);
    }
    unsigned frac = s->f->integer_mv ? 3 :
                    symbol(s, cls ? cdf->mv_fr[kind][axis] : cdf->mv_class0_fr[kind][axis][d], 4);
    unsigned half = !s->f->high_precision ? 1 :
                    symbol(s, cls ? cdf->mv_hp[kind][axis] : cdf->mv_class0_hp[kind][axis], 2);
    mag += 8 * d + 2 * frac + half + 1;
    return neg ? -(int)mag : (int)mag;
}

static Vector read_mv(Tile *s, Vector pred, unsigned intrabc) {
    unsigned joint = symbol(s, s->cdf->mv_joint[intrabc], 4);
    if (joint & 2) pred.y += mv_component(s, intrabc, 0);
    if (joint & 1) pred.x += mv_component(s, intrabc, 1);
    if (magnitude(pred.y) >= 16384 || magnitude(pred.x) >= 16384) fail(s, AV1_INVALID);
    return pred;
}

static unsigned list_mode(unsigned mode, unsigned list) {
    static const uint8_t by_list[2][8] = {
        {MODE_NEAREST, MODE_NEAR, MODE_NEAREST, MODE_NEW, MODE_NEAR, MODE_NEW, MODE_GLOBAL, MODE_NEW},
        {MODE_NEAREST, MODE_NEAR, MODE_NEW, MODE_NEAREST, MODE_NEW, MODE_NEAR, MODE_GLOBAL, MODE_NEW}
    };
    return mode < MODE_NN ? mode : by_list[list][mode - MODE_NN];
}

static void read_mv_mode(Tile *s, Block *b, const Stack *st) {
    Av1ModeCdf *m = &s->cdf->mode;
    unsigned y;
    if (b->mode.skip_mode) y = MODE_NN;
    else if (feature(s, b, 6) || feature(s, b, 7)) y = MODE_GLOBAL;
    else if (st->lists == 2) {
        unsigned ctx = s->t->Compound_Mode_Ctx_Map[st->ref_ctx >> 1][av1_min(st->new_ctx, 4)];
        y = MODE_NN + symbol(s, m->Compound_Mode[ctx], 8);
    } else if (!symbol(s, m->New_Mv[st->new_ctx], 2)) y = MODE_NEW;
    else if (!symbol(s, m->Zero_Mv[st->zero_ctx], 2)) y = MODE_GLOBAL;
    else y = MODE_NEAREST + symbol(s, m->Ref_Mv[st->ref_ctx], 2);
    b->mode.mode = (uint8_t)y;
    unsigned drl = 0;
    unsigned near = list_mode(y, 0) == MODE_NEAR || list_mode(y, 1) == MODE_NEAR;
    if (y == MODE_NEW || y == MODE_NEWNEW || near) {
        drl = near;
        for (unsigned i = near; i < near + 2 && i + 1 < st->n; ++i) {
            unsigned ctx = st->item[i].weight < NEIGHBOR_WEIGHT ? 2 :
                           st->item[i + 1].weight < NEIGHBOR_WEIGHT;
            if (!symbol(s, m->Drl_Mode[ctx], 2)) break;
            drl = i + 1;
        }
    }
    for (unsigned i = 0; i < st->lists; ++i) {
        unsigned mode = list_mode(y, i);
        unsigned index = mode == MODE_NEAREST || (mode == MODE_NEW && st->n <= 1) ? 0 : drl;
        Vector v = mode == MODE_GLOBAL ? st->global[i] : st->item[index].mv[i];
        if (mode == MODE_NEW) v = read_mv(s, v, 0);
        b->mode.mv[i][0] = (int16_t)v.y;
        b->mode.mv[i][1] = (int16_t)v.x;
    }
}

static unsigned overlappable(Tile *s, const Block *b) {
    if (b->above) {
        for (unsigned x = b->col; x < av1_min(s->col1, b->col + b->bw); x += 2)
            if (cell(s, b->row - 1, x | 1)->ref[0]) return 1;
    }
    if (b->left) {
        for (unsigned y = b->row; y < av1_min(s->row1, b->row + b->bh); y += 2)
            if (cell(s, y | 1, b->col - 1)->ref[0]) return 1;
    }
    return 0;
}

static unsigned matching_sample(const Av1Mi *candidate, unsigned ref) {
    return candidate && candidate->ref[0] == ref && candidate->ref[1] == REF_NONE;
}

static unsigned is_scaled_ref(const Tile *s, unsigned ref) {
    const Av1Ref *r = &s->parser->ref[s->f->refs[ref - 1]];
    unsigned x_scale = ((r->upscaled_width << 14) + (s->f->width / 2)) / s->f->width;
    unsigned y_scale = ((r->height << 14) + (s->f->height / 2)) / s->f->height;
    return x_scale != 16384u || y_scale != 16384u;
}

typedef struct {
    int32_t list[8][4];
    unsigned count, scanned;
} WarpSamples;

static void add_warp_sample(Tile *s, const Block *b, WarpSamples *ws, int dr, int dc) {
    if (ws->scanned >= 8) return;
    int mv_row = (int)b->row + dr, mv_col = (int)b->col + dc;
    const Av1Mi *m = neighbor(s, mv_row, mv_col);
    if (!matching_sample(m, b->mode.ref[0])) return;
    unsigned cw = bwidth(s, m->block_size), ch = bheight(s, m->block_size);
    unsigned cr = (unsigned)mv_row & ~(ch - 1), cc = (unsigned)mv_col & ~(cw - 1);
    const Av1Mi *cm = cell(s, cr, cc);
    int32_t mid_y = (int32_t)(cr * 4 + ch * 2 - 1);
    int32_t mid_x = (int32_t)(cc * 4 + cw * 2 - 1);
    int threshold = av1_clip((int)av1_max(b->bw, b->bh) * 4, 16, 112);
    int diff = magnitude((int)cm->mv[0][0] - (int)b->mode.mv[0][0]) +
               magnitude((int)cm->mv[0][1] - (int)b->mode.mv[0][1]);
    unsigned valid = diff <= threshold;
    ++ws->scanned;
    if (!valid && ws->scanned > 1) return;
    ws->list[ws->count][0] = mid_y * 8;
    ws->list[ws->count][1] = mid_x * 8;
    ws->list[ws->count][2] = mid_y * 8 + cm->mv[0][0];
    ws->list[ws->count][3] = mid_x * 8 + cm->mv[0][1];
    if (valid) ++ws->count;
}

static unsigned find_warp_samples(Tile *s, const Block *b, WarpSamples *ws) {
    ws->count = ws->scanned = 0;
    unsigned top_left = 1, top_right = 1;
    if (b->above) {
        unsigned w = bwidth(s, b->above->block_size);
        if (b->bw <= w) {
            unsigned offset = b->col & (w - 1);
            top_left = !offset;
            top_right = w - offset <= b->bw;
            add_warp_sample(s, b, ws, -1, 0);
        } else {
            for (unsigned x = 0; x < av1_min(b->bw, s->col1 - b->col);) {
                const Av1Mi *candidate = cell(s, b->row - 1, b->col + x);
                add_warp_sample(s, b, ws, -1, (int)x);
                x += av1_min(b->bw, bwidth(s, candidate->block_size));
            }
        }
    }
    if (b->left) {
        unsigned h = bheight(s, b->left->block_size);
        if (b->bh <= h) {
            if (b->row & (h - 1)) top_left = 0;
            add_warp_sample(s, b, ws, 0, -1);
        } else {
            for (unsigned y = 0; y < av1_min(b->bh, s->row1 - b->row);) {
                const Av1Mi *candidate = cell(s, b->row + y, b->col - 1);
                add_warp_sample(s, b, ws, (int)y, -1);
                y += av1_min(b->bh, bheight(s, candidate->block_size));
            }
        }
    }
    if (top_left) add_warp_sample(s, b, ws, -1, -1);
    if (top_right && av1_max(b->bw, b->bh) <= 16) add_warp_sample(s, b, ws, -1, (int)b->bw);
    if (!ws->count && ws->scanned) ws->count = 1;
    return ws->count;
}

static void pack_inter_meta(Av1Mi *m, unsigned motion_mode, unsigned ctype,
                            unsigned ii, unsigned ii_mode, unsigned wedge_ii,
                            unsigned wedge_idx, unsigned sign_mask,
                            unsigned cidx, unsigned cgroup) {
    m->inter_pack = (uint8_t)((motion_mode & 3u) | ((ctype & 7u) << 2) |
                              ((ii_mode & 3u) << 5) | ((sign_mask & 1u) << 7));
    m->inter_extra = (uint8_t)((wedge_idx & 15u) | ((ii & 1u) << 4) |
                               ((wedge_ii & 1u) << 5) | ((cidx & 1u) << 6) |
                               ((cgroup & 1u) << 7));
}

static void compound_type(Tile *s, Block *b, unsigned motion_mode,
                          unsigned ii, unsigned ii_mode, unsigned wedge_ii, unsigned wedge_idx) {
    unsigned cidx = 1, cgroup = 0, ctype = AV1_COMP_AVERAGE, sign_mask = 0;
    if (b->mode.skip_mode) {
        pack_inter_meta(&b->mode, motion_mode, AV1_COMP_AVERAGE, 0, 0, 0, 0, 0, 1, 0);
        return;
    }
    if (!compound(&b->mode)) {
        ctype = ii ? (wedge_ii ? AV1_COMP_WEDGE : AV1_COMP_INTRA) : AV1_COMP_AVERAGE;
        pack_inter_meta(&b->mode, motion_mode, ctype, ii, ii_mode, wedge_ii, wedge_idx, 0, 1, 0);
        return;
    }
    Av1ModeCdf *m = &s->cdf->mode;
    const Av1Mi *neigh[2] = {b->above, b->left};
    unsigned group = 0, average = 0;
    for (unsigned i = 0; i < 2; ++i) {
        const Av1Mi *n = neigh[i];
        if (!n) continue;
        group += compound(n) ? av1_mi_compound_group(n) : n->ref[0] == REF_ALT ? 3 : 0;
        average += compound(n) ? av1_mi_compound_idx(n) : n->ref[0] == REF_ALT;
    }
    if (s->parser->seq.masked) cgroup = symbol(s, m->Comp_Group_Idx[av1_min(5, group)], 2);
    if (cgroup) {
        if (!s->t->Wedge_Bits[b->size]) {
            ctype = AV1_COMP_DIFFWTD;
        } else {
            ctype = symbol(s, m->Compound_Type[b->size], 2);
        }
        if (ctype == AV1_COMP_WEDGE) {
            wedge_idx = symbol(s, m->Wedge_Index[b->size], 16);
            sign_mask = literal(s, 1);
        } else {
            sign_mask = literal(s, 1);
        }
    } else if (s->parser->seq.joint) {
        int first = distance(s, order(s, b->mode.ref[0]), s->f->order_hint);
        int second = distance(s, order(s, b->mode.ref[1]), s->f->order_hint);
        average += magnitude(first) == magnitude(second) ? 3 : 0;
        cidx = symbol(s, m->Compound_Idx[average], 2);
        ctype = cidx ? AV1_COMP_AVERAGE : AV1_COMP_DISTANCE;
    }
    pack_inter_meta(&b->mode, motion_mode, ctype, 0, 0, 0, wedge_idx, sign_mask, cidx, cgroup);
}

static unsigned neighbor_filter(const Av1Mi *m, const Block *b, unsigned dir) {
    if (m && (m->ref[0] == b->mode.ref[0] || m->ref[1] == b->mode.ref[0])) return m->filter[dir];
    return 3;
}

static void inter_tools(Tile *s, Block *b) {
    Av1ModeCdf *m = &s->cdf->mode;
    unsigned co = compound(&b->mode), large = av1_min(b->bw, b->bh) >= 2;
    unsigned ref = b->mode.ref[0], gm = s->f->gm_type[ref - 1];
    unsigned global = b->mode.mode == MODE_GLOBAL || b->mode.mode == MODE_GLOBALGLOBAL;
    unsigned skip = b->mode.skip_mode, motion_mode = AV1_MOTION_SIMPLE;
    unsigned ii = 0, ii_mode = 0, wedge_ii = 0, wedge_idx = 0;
    if (!skip && s->parser->seq.interintra && !co && b->size >= BLOCK_8X8 && b->size <= BLOCK_32X32) {
        unsigned group = s->t->Size_Group[b->size] - 1;
        if (symbol(s, m->Inter_Intra[group], 2)) {
            ii = 1;
            ii_mode = symbol(s, m->Inter_Intra_Mode[group], 4);
            b->mode.ref[1] = REF_INTRA;
            wedge_ii = symbol(s, m->Wedge_Inter_Intra[b->size], 2);
            if (wedge_ii) wedge_idx = symbol(s, m->Wedge_Index[b->size], 16);
        }
    }
    if (!skip && s->f->motion_switchable && large && (s->f->integer_mv || !global || gm <= 1) &&
        !co && b->mode.ref[1] == REF_NONE && overlappable(s, b)) {
        WarpSamples ws;
        unsigned ns = find_warp_samples(s, b, &ws);
        if (s->f->integer_mv || !s->f->warped || !ns || is_scaled_ref(s, ref)) {
            motion_mode = symbol(s, m->Use_Obmc[b->size], 2) ? AV1_MOTION_OBMC : AV1_MOTION_SIMPLE;
        } else {
            motion_mode = symbol(s, m->Motion_Mode[b->size], 3);
        }
    }
    compound_type(s, b, motion_mode, ii, ii_mode, wedge_ii, wedge_idx);
    unsigned warp = motion_mode == AV1_MOTION_LOCALWARP;
    unsigned translation = gm == 1 || (co && s->f->gm_type[b->mode.ref[1] - 1] == 1);
    unsigned need = !skip && !warp && (!large || !global || translation);
    for (unsigned dir = 0; dir < 2; ++dir) {
        unsigned filter = s->f->filter;
        if (filter == 4) {
            filter = 0;
            if (need && (dir == 0 || s->parser->seq.dual_filter)) {
                unsigned up = neighbor_filter(b->above, b, dir), left = neighbor_filter(b->left, b, dir);
                unsigned type = up == left || left == 3 ? up : up == 3 ? left : 3;
                filter = symbol(s, m->Interp_Filter[8 * dir + 4 * co + type], 3);
            } else if (dir) filter = b->mode.filter[0];
        }
        b->mode.filter[dir] = (uint8_t)filter;
    }
}

/* AV1 Section 7.11.3.15 Distance weights process */
static void compute_dist_weights(const Tile *s, unsigned ref0, unsigned ref1,
                                 uint8_t *fwd_w, uint8_t *bck_w) {
    static const uint8_t q_weight[4][2] = {{2, 3}, {2, 5}, {2, 7}, {1, 31}};
    static const uint8_t q_lookup[4][2] = {{9, 7}, {11, 5}, {12, 4}, {13, 3}};
    int d1 = av1_clip(magnitude(distance(s, order(s, ref0), s->f->order_hint)), 0, 31);
    int d0 = av1_clip(magnitude(distance(s, order(s, ref1), s->f->order_hint)), 0, 31);
    unsigned ord = (unsigned)(d0 <= d1);
    if (!d0 || !d1) {
        *fwd_w = q_lookup[3][ord];
        *bck_w = q_lookup[3][1 - ord];
        return;
    }
    unsigned i;
    for (i = 0; i < 3; ++i) {
        int c0 = q_weight[i][ord], c1 = q_weight[i][1 - ord];
        if (ord ? (d0 * c0 > d1 * c1) : (d0 * c0 < d1 * c1)) break;
    }
    *fwd_w = q_lookup[i][ord];
    *bck_w = q_lookup[i][1 - ord];
}

void av1_build_inter_record(Tile *s, const Block *b, Av1ReconInter *rec) {
    av1_zero(rec, sizeof(*rec));
    rec->row = (uint16_t)b->row;
    rec->col = (uint16_t)b->col;
    rec->size = (uint8_t)b->size;
    rec->bw = (uint8_t)b->bw;
    rec->bh = (uint8_t)b->bh;
    rec->chroma = (uint8_t)b->chroma;
    if (b->intrabc) {
        rec->intrabc = 1;
        rec->mv[0][0] = b->mode.mv[0][0];
        rec->mv[0][1] = b->mode.mv[0][1];
        return;
    }
    unsigned co = compound(&b->mode);
    rec->is_compound = (uint8_t)co;
    rec->motion_mode = (uint8_t)av1_mi_motion_mode(&b->mode);
    rec->compound_type = (uint8_t)av1_mi_compound_type(&b->mode);
    rec->interintra = (uint8_t)av1_mi_interintra(&b->mode);
    rec->interintra_mode = (uint8_t)av1_mi_interintra_mode(&b->mode);
    rec->wedge_interintra = (uint8_t)av1_mi_wedge_interintra(&b->mode);
    rec->wedge_index = (uint8_t)av1_mi_wedge_index(&b->mode);
    rec->wedge_sign_or_mask = (uint8_t)av1_mi_wedge_sign_or_mask(&b->mode);
    rec->ref_slot[0] = s->f->refs[b->mode.ref[0] - 1];
    rec->ref_slot[1] = co ? s->f->refs[b->mode.ref[1] - 1] : 255;
    rec->filter[0] = b->mode.filter[0];
    rec->filter[1] = b->mode.filter[1];
    rec->mv[0][0] = b->mode.mv[0][0];
    rec->mv[0][1] = b->mode.mv[0][1];
    rec->mv[1][0] = b->mode.mv[1][0];
    rec->mv[1][1] = b->mode.mv[1][1];
    rec->above_avail = (uint8_t)(b->row > s->row0);
    rec->left_avail = (uint8_t)(b->col > s->col0);
    rec->above_chroma_avail = (uint8_t)(b->bh == 1 ? ((int)b->row - 2 >= (int)s->row0) : (b->row > s->row0));
    rec->left_chroma_avail = (uint8_t)(b->bw == 1 ? ((int)b->col - 2 >= (int)s->col0) : (b->col > s->col0));

    if (rec->compound_type == AV1_COMP_DISTANCE && co) {
        compute_dist_weights(s, b->mode.ref[0], b->mode.ref[1], &rec->fwd_weight, &rec->bck_weight);
    }

    if (!s->f->integer_mv && b->bw >= 2 && b->bh >= 2) {
        unsigned local_valid = 0;
        int32_t local_params[6] = {0};
        if (rec->motion_mode == AV1_MOTION_LOCALWARP) {
            WarpSamples ws;
            unsigned ns = find_warp_samples(s, b, &ws);
            if (ns) local_valid = av1_estimate_warp(b->row, b->col, b->bw, b->bh,
                                                    b->mode.mv[0][0], b->mode.mv[0][1],
                                                    ws.list, ns, local_params);
        }
        unsigned global = b->mode.mode == MODE_GLOBAL || b->mode.mode == MODE_GLOBALGLOBAL;
        for (unsigned list = 0; list < 1u + co; ++list) {
            unsigned r = b->mode.ref[list];
            if (local_valid) {
                rec->use_warp[list] = 1;
                for (unsigned k = 0; k < 6; ++k) rec->warp_params[list][k] = local_params[k];
            } else if (global && r >= REF_LAST && s->f->gm_type[r - 1] > 1 &&
                       !is_scaled_ref(s, r) && av1_setup_shear(s->f->gm[r - 1], NULL, NULL, NULL, NULL)) {
                rec->use_warp[list] = 2;
                for (unsigned k = 0; k < 6; ++k) rec->warp_params[list][k] = s->f->gm[r - 1][k];
            }
        }
    }

    if (b->chroma && (b->bw < 2 || b->bh < 2)) {
        unsigned cr0 = b->row & ~1u, cc0 = b->col & ~1u;
        unsigned nh = b->bh == 1 ? 2u : 1u, nw = b->bw == 1 ? 2u : 1u;
        unsigned some_intra = 0;
        for (unsigned r = 0; r < nh; ++r)
            for (unsigned c = 0; c < nw; ++c)
                if (cell(s, cr0 + r, cc0 + c)->ref[0] == REF_INTRA) some_intra = 1;
        if (!some_intra) {
            rec->sub_chroma = 1;
            for (unsigned r = 0; r < nh; ++r) {
                for (unsigned c = 0; c < nw; ++c) {
                    const Av1Mi *m = cell(s, cr0 + r, cc0 + c);
                    Av1SubInter *sub = &rec->sub_mv[r * nw + c];
                    sub->is_compound = (uint8_t)compound(m);
                    sub->ref_slot[0] = s->f->refs[m->ref[0] - 1];
                    sub->ref_slot[1] = sub->is_compound ? s->f->refs[m->ref[1] - 1] : 255;
                    sub->filter[0] = m->filter[0];
                    sub->filter[1] = m->filter[1];
                    sub->mv[0][0] = m->mv[0][0]; sub->mv[0][1] = m->mv[0][1];
                    sub->mv[1][0] = m->mv[1][0]; sub->mv[1][1] = m->mv[1][1];
                }
            }
        }
    }

    if (rec->motion_mode == AV1_MOTION_OBMC) {
        if (b->above) {
            unsigned nlimit = av1_min(4, s->t->Mi_Width_Log2[b->size]);
            unsigned x4 = b->col, n = 0, xlim = av1_min(s->f->mi_cols, b->col + b->bw);
            while (n < nlimit && x4 < xlim) {
                const Av1Mi *m = cell(s, b->row - 1, x4 | 1);
                unsigned step4 = (unsigned)av1_clip((int)bwidth(s, m->block_size), 2, 16);
                if (m->ref[0] > REF_INTRA) {
                    Av1ObmcCand *c = &rec->obmc_above[n++];
                    c->mv[0] = m->mv[0][0]; c->mv[1] = m->mv[0][1];
                    c->ref_slot = s->f->refs[m->ref[0] - 1];
                    c->filter[0] = m->filter[0]; c->filter[1] = m->filter[1];
                    c->x4 = (uint16_t)x4; c->y4 = (uint16_t)b->row;
                    c->step4 = (uint8_t)step4;
                }
                x4 += step4;
            }
            rec->obmc_above_n = (uint8_t)n;
        }
        if (b->left) {
            unsigned nlimit = av1_min(4, s->t->Mi_Height_Log2[b->size]);
            unsigned y4 = b->row, n = 0, ylim = av1_min(s->f->mi_rows, b->row + b->bh);
            while (n < nlimit && y4 < ylim) {
                const Av1Mi *m = cell(s, y4 | 1, b->col - 1);
                unsigned step4 = (unsigned)av1_clip((int)bheight(s, m->block_size), 2, 16);
                if (m->ref[0] > REF_INTRA) {
                    Av1ObmcCand *c = &rec->obmc_left[n++];
                    c->mv[0] = m->mv[0][0]; c->mv[1] = m->mv[0][1];
                    c->ref_slot = s->f->refs[m->ref[0] - 1];
                    c->filter[0] = m->filter[0]; c->filter[1] = m->filter[1];
                    c->x4 = (uint16_t)b->col; c->y4 = (uint16_t)y4;
                    c->step4 = (uint8_t)step4;
                }
                y4 += step4;
            }
            rec->obmc_left_n = (uint8_t)n;
        }
    }
}

void av1_read_inter(Tile *s, Block *b) {
    if (!b->intrabc) read_refs(s, b);
    Stack st;
    mv_stack(s, b, &st);
    if (b->intrabc) {
        Vector v = st.item[0].mv[0], zero = {0, 0};
        if (equal(v, zero)) v = st.item[1].mv[0];
        if (equal(v, zero)) {
            if (b->row - s->row0 < s->sb) v.x = -32 * (int)s->sb - 2048;
            else v.y = -32 * (int)s->sb;
        }
        v = read_mv(s, v, 1);
        b->mode.mv[0][0] = (int16_t)v.y;
        b->mode.mv[0][1] = (int16_t)v.x;
        b->mode.filter[0] = b->mode.filter[1] = 3;
    } else if (b->mode.ref[0] != REF_INTRA && s->e.bits.status == AV1_OK) {
        read_mv_mode(s, b, &st);
        inter_tools(s, b);
    } else fail(s, AV1_INVALID);
}
