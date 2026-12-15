// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

typedef struct {
    int16_t x, y;
} Vector;

typedef struct {
    Vector vec[2];
    int8_t ref[2];
} Candidate;

typedef struct {
    unsigned x, y, w, h;
} Block;

static unsigned same(Vector a, Vector b)
{
    return a.x == b.x && a.y == b.y;
}

static int16_t wrap_mv(int32_t v)
{
    uint16_t u = (uint16_t)v;
    return u <= INT16_MAX ? (int16_t)u : (int16_t)((int32_t)u - 65536);
}

static unsigned magnitude(int v)
{
    return v < 0 ? (unsigned)-v : (unsigned)v;
}

static int16_t scale_component(int16_t v, int factor)
{
    int product = factor * v;
    int shifted = (magnitude(product) + 127) >> 8;
    return hevc_clip(product < 0 ? -shifted : shifted, INT16_MIN, INT16_MAX);
}

/* POC differences are clipped before the signed 32-bit division in 8.5.3. */
static Vector scale(Vector v, int64_t td, int64_t tb)
{
    if (td == tb || td == 0)
        return v;
    int d = td < -128 ? -128 : td > 127 ? 127 : (int)td;
    int b = tb < -128 ? -128 : tb > 127 ? 127 : (int)tb;
    int t = (16384 + (int)(magnitude(d) >> 1)) / d;
    int factor = hevc_clip((b * t + 32) >> 6, -4096, 4095);
    Vector result = {scale_component(v.x, factor), scale_component(v.y, factor)};
    return result;
}

static unsigned col_vector(const HevcJob *j, unsigned x, unsigned y, unsigned list,
                           const HevcReference *ref, Vector *out)
{
    const HevcRefPic *p = j->collocated;
    if (x >= p->width || y >= p->height)
        return 0;
    unsigned stride = (p->width + 15) >> 4;
    const HevcMotion *m = p->motion ? &p->motion[(y >> 4) * stride + (x >> 4)]
                                  : j->sink.motion(j->sink.opaque, p, x, y);
    if (!m || !m->used)
        return 0;
    unsigned l = m->used == 3 ? (j->low_delay ? list : 1u - j->slice->col_list)
                              : (m->used == 2);
    if (((m->long_term >> l) & 1) != ref->long_term)
        return 0;
    Vector v = {m->x[l], m->y[l]};
    *out = ref->long_term ? v : scale(v, (int64_t)p->poc - m->poc[l],
                                     (int64_t)j->slice->poc - ref->poc);
    return 1;
}

static unsigned temporal(const HevcJob *j, Block b, unsigned l, unsigned idx,
                         Vector *out)
{
    if (!j->collocated || (!j->collocated->motion && !j->sink.motion))
        return 0;
    const HevcReference *ref = &j->slice->list[l][idx];
    const HevcSps *s = j->slice->sps;
    unsigned x = b.x + b.w, y = b.y + b.h;
    if ((y >> s->ctb) == (b.y >> s->ctb) && x < s->width && y < s->height &&
        col_vector(j, x, y, l, ref, out))
        return 1;
    return col_vector(j, b.x + (b.w >> 1), b.y + (b.h >> 1), l, ref, out);
}

static const HevcCell *partner(const HevcJob *j, int x, int y)
{
    const HevcCell *c = hevc_neighbor(j, x, y);
    return c && c->motion.used ? c : NULL;
}

static unsigned find_predictor(const HevcSlice *s, const HevcCell *const *cells,
                               unsigned n, unsigned list, unsigned idx,
                               unsigned scaled, Vector *result)
{
    const HevcReference *r = &s->list[list][idx];
    for (unsigned i = 0; i < n; ++i) {
        if (cells[i] == NULL)
            continue;
        const HevcMotion *m = &cells[i]->motion;
        for (unsigned j = 0; j < 2; ++j) {
            unsigned l = list ^ j;
            if (!(m->used & (1u << l)))
                continue;
            unsigned match = scaled ? ((m->long_term >> l) & 1) == r->long_term
                                    : m->poc[l] == r->poc;
            if (match) {
                Vector v = {m->x[l], m->y[l]};
                *result = scaled && !r->long_term ?
                    scale(v, (int64_t)s->poc - m->poc[l], (int64_t)s->poc - r->poc) : v;
                return 1;
            }
        }
    }
    return 0;
}

static Vector amvp(const HevcJob *j, Block b, unsigned list, unsigned idx, unsigned select)
{
    int x = b.x, y = b.y, right = x + b.w, bottom = y + b.h;
    const HevcCell *left[] = {partner(j, x - 1, bottom), partner(j, x - 1, bottom - 1)};
    const HevcCell *above[] = {partner(j, right, y - 1), partner(j, right - 1, y - 1),
                              partner(j, x - 1, y - 1)};
    const HevcSlice *s = j->slice;
    Vector a, d, list_mv[2] = {{0, 0}, {0, 0}};
    unsigned have_a = find_predictor(s, left, 2, list, idx, 0, &a) ||
                      find_predictor(s, left, 2, list, idx, 1, &a);
    unsigned have_b = find_predictor(s, above, 3, list, idx, 0, &d);
    if (!left[0] && !left[1]) {
        if (have_b) {
            a = d;
            have_a = 1;
        }
        have_b = find_predictor(s, above, 3, list, idx, 1, &d);
    }
    unsigned count = 0;
    if (have_a)
        list_mv[count++] = a;
    if (have_b && (!have_a || !same(a, d)))
        list_mv[count++] = d;
    if (count < 2 && temporal(j, b, list, idx, &d))
        list_mv[count] = d;
    return list_mv[select];
}

static const HevcCell *merge_partner(const HevcJob *j, Block b, int x, int y)
{
    if (x < 0 || y < 0)
        return NULL;
    unsigned shift = j->slice->pps->merge_level;
    if ((b.x >> shift) == ((unsigned)x >> shift) &&
        (b.y >> shift) == ((unsigned)y >> shift))
        return NULL;
    return partner(j, x, y);
}

static unsigned same_partner(const HevcCell *a, const HevcCell *b)
{
    if (!a || !b || a->motion.used != b->motion.used)
        return 0;
    for (unsigned l = 0; l < 2; ++l)
        if ((a->motion.used & (1u << l)) &&
            (a->ref[l] != b->ref[l] || a->motion.x[l] != b->motion.x[l] ||
             a->motion.y[l] != b->motion.y[l]))
            return 0;
    return 1;
}

static Candidate spatial(const HevcCell *c)
{
    Candidate p;
    for (unsigned l = 0; l < 2; ++l) {
        p.ref[l] = c->ref[l];
        p.vec[l].x = c->motion.x[l];
        p.vec[l].y = c->motion.y[l];
    }
    return p;
}

static Candidate merge(const HevcJob *j, const HevcCu *cu, unsigned part, Block b,
                       unsigned idx)
{
    const HevcSlice *s = j->slice;
    unsigned no_bi = b.w + b.h == 12;
    if (s->pps->merge_level > 2 && cu->log2_size == 3) {
        b = (Block){cu->x, cu->y, 8, 8};
        part = 0;
    }
    int x = b.x, y = b.y, right = x + b.w, bottom = y + b.h;
    unsigned split_x = cu->part == HEVC_Nx2N || cu->part == HEVC_nLx2N || cu->part == HEVC_nRx2N;
    unsigned split_y = cu->part == HEVC_2NxN || cu->part == HEVC_2NxnU || cu->part == HEVC_2NxnD;
    const HevcCell *a1 = part == 1 && split_x ? NULL : merge_partner(j, b, x - 1, bottom - 1);
    const HevcCell *b1 = part == 1 && split_y ? NULL : merge_partner(j, b, right - 1, y - 1);
    const HevcCell *b0 = merge_partner(j, b, right, y - 1);
    const HevcCell *ca0 = merge_partner(j, b, x - 1, bottom);
    const HevcCell *b2 = merge_partner(j, b, x - 1, y - 1);
    Candidate cand[6];
    unsigned n = 0;
    if (a1)
        cand[n++] = spatial(a1);
    if (b1 && !same_partner(a1, b1))
        cand[n++] = spatial(b1);
    if (b0 && !same_partner(b1, b0))
        cand[n++] = spatial(b0);
    if (ca0 && !same_partner(a1, ca0))
        cand[n++] = spatial(ca0);
    if (n < 4 && b2 && !same_partner(a1, b2) && !same_partner(b1, b2))
        cand[n++] = spatial(b2);
    Candidate zero = {{{0, 0}, {0, 0}}, {-1, -1}};
    if (n <= idx) {
        Candidate t = zero;
        for (unsigned l = 0; l < 2; ++l)
            if (s->refs[l] && temporal(j, b, l, 0, &t.vec[l]))
                t.ref[l] = 0;
        if (t.ref[0] >= 0 || t.ref[1] >= 0)
            cand[n++] = t;
    }
    if (n <= idx && s->type == HEVC_B) {
        /* Ordered pairs of different candidates, Table 8-7. */
        unsigned original = n;
        for (unsigned k = 1; k < original && n <= idx; ++k)
            for (unsigned i = 0; i < 2 * k && n <= idx; ++i) {
                const Candidate *a = &cand[i & 1 ? k : i / 2];
                const Candidate *d = &cand[i & 1 ? i / 2 : k];
                if (a->ref[0] < 0 || d->ref[1] < 0)
                    continue;
                if (s->list[0][a->ref[0]].poc == s->list[1][d->ref[1]].poc &&
                    same(a->vec[0], d->vec[1]))
                    continue;
                cand[n++] = (Candidate){{a->vec[0], d->vec[1]}, {a->ref[0], d->ref[1]}};
            }
    }
    Candidate chosen = zero;
    if (n > idx) {
        chosen = cand[idx];
    } else {
        unsigned refs = s->refs[0];
        if (s->type == HEVC_B && s->refs[1] < refs)
            refs = s->refs[1];
        unsigned z = idx - n < refs ? idx - n : 0;
        chosen.ref[0] = z;
        if (s->type == HEVC_B)
            chosen.ref[1] = z;
    }
    if (no_bi && chosen.ref[0] >= 0) {
        chosen.ref[1] = -1;
        chosen.vec[1] = (Vector){0, 0};
    }
    return chosen;
}

static unsigned reference_index(HevcCabac *c, unsigned refs)
{
    unsigned idx = 0;
    while (idx < 2 && idx + 1 < refs && hevc_cabac_decision(c, H_REF + idx))
        ++idx;
    if (idx == 2)
        idx += hevc_unary(c, refs - 3);
    return idx;
}

static Vector difference(HevcCabac *c)
{
    unsigned a[2], b[2];
    for (unsigned i = 0; i < 2; ++i)
        a[i] = hevc_cabac_decision(c, H_MVD0);
    for (unsigned i = 0; i < 2; ++i)
        b[i] = a[i] && hevc_cabac_decision(c, H_MVD1);
    int16_t mv[2];
    for (unsigned i = 0; i < 2; ++i) {
        uint32_t mag = b[i] ? 2 + hevc_eg(c, 1, 14) : a[i];
        unsigned sign = a[i] && hevc_cabac_bypass(c);
        if (mag > 32767 + sign)
            c->bits.error = HEVC_INVALID;
        mv[i] = wrap_mv(sign ? -(int32_t)mag : (int32_t)mag);
    }
    return (Vector){mv[0], mv[1]};
}

__attribute__((optimize("O2")))
void hevc_motion(HevcJob *j, HevcCu *cu, unsigned index, unsigned x, unsigned y,
                 unsigned w, unsigned h, unsigned depth)
{
    const HevcSlice *s = j->slice;
    HevcCabac *c = &j->cabac;
    HevcPu *p = &cu->pu[index];
    p->x = x;
    p->y = y;
    p->width = w;
    p->height = h;
    Block block = {x, y, w, h};
    Candidate candidate = {{{0, 0}, {0, 0}}, {-1, -1}};
    p->merge = cu->pred == HEVC_SKIP || hevc_cabac_decision(c, H_MERGE);
    if (p->merge) {
        if (s->max_merge > 1 && hevc_cabac_decision(c, H_MERGE_IDX))
            p->merge_index = 1 + hevc_unary(c, s->max_merge - 2);
        candidate = merge(j, cu, index, block, p->merge_index);
    } else {
        unsigned used = 1;
        if (s->type == HEVC_B) {
            if (w + h != 12 && hevc_cabac_decision(c, H_INTER_IDC + depth))
                used = 3;
            else
                used <<= hevc_cabac_decision(c, H_INTER_IDC + 4);
        }
        for (unsigned l = 0; l < 2; ++l) {
            if (!(used & (1u << l)))
                continue;
            unsigned idx = reference_index(c, s->refs[l]);
            Vector delta = {0, 0};
            if (!(l == 1 && used == 3 && s->mvd_l1_zero))
                delta = difference(c);
            p->mvd[l][0] = delta.x;
            p->mvd[l][1] = delta.y;
            p->mvp[l] = hevc_cabac_decision(c, H_MVP);
            Vector v = amvp(j, block, l, idx, p->mvp[l]);
            candidate.vec[l].x = wrap_mv((int32_t)v.x + delta.x);
            candidate.vec[l].y = wrap_mv((int32_t)v.y + delta.y);
            candidate.ref[l] = idx;
        }
    }
    for (unsigned l = 0; l < 2; ++l) {
        p->ref[l] = candidate.ref[l];
        if (candidate.ref[l] < 0)
            continue;
        if ((unsigned)candidate.ref[l] >= s->refs[l]) {
            c->bits.error = HEVC_INVALID;
            return;
        }
        const HevcReference *r = &s->list[l][candidate.ref[l]];
        p->motion.used |= 1u << l;
        p->motion.long_term |= r->long_term << l;
        p->motion.poc[l] = r->poc;
        p->motion.x[l] = candidate.vec[l].x;
        p->motion.y[l] = candidate.vec[l].y;
    }
    unsigned nx = w >> 2;
    const HevcMotion pm = p->motion;
    int8_t r0 = p->ref[0], r1 = p->ref[1];
    for (unsigned by = y; by < y + h; by += 4) {
        HevcCell *row = hevc_cell(j, x, by);
        for (unsigned kx = 0; kx < nx; ++kx) {
            row[kx].motion = pm;
            row[kx].ref[0] = r0;
            row[kx].ref[1] = r1;
            row[kx].ready = 1;
        }
    }
}
