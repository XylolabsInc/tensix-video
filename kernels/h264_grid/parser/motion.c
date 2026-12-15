// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("O2")
#endif

typedef struct {
    unsigned x, y, width, height, lists;
    unsigned sub_width, sub_height;
} Partition;

typedef struct {
    H264Mv mv;
    int ref;
    unsigned available;
} Candidate;

static const H264Mv zero_mv = {0, 0};

unsigned h264_luma_raster(unsigned scan)
{
    return ((scan & 1) | ((scan & 4) >> 1)) + ((scan & 2) << 1) + (scan & 8);
}

unsigned h264_quad(unsigned raster)
{
    return ((raster & 2) >> 1) | ((raster & 8) >> 2);
}

H264Neighbour h264_neighbour(const H264MbJob *j, int x, int y, unsigned width)
{
    H264Neighbour n = {0, 0};
    if (y >= 0) {
        if (x < 0) {
            n.mb = j->mb_left;
            x += (int)width;
        } else if (x >= (int)width) {
            return n;
        } else {
            n.mb = j->mb;
        }
    } else {
        y += (int)width;
        if (x < 0) {
            n.mb = j->mb_topleft;
            x += (int)width;
        } else if (x >= (int)width) {
            n.mb = j->mb_topright;
            x -= (int)width;
        } else {
            n.mb = j->mb_top;
        }
    }
    if (n.mb)
        n.block = (unsigned)y * width + (unsigned)x;
    return n;
}

static H264Neighbour motion_neighbour(const H264MbJob *j, int x, int y,
                                       unsigned done)
{
    H264Neighbour n = h264_neighbour(j, x, y, 4);
    if (n.mb == j->mb && !(done & (1u << n.block)))
        n.mb = 0;
    return n;
}

static Candidate candidate(H264Neighbour n, unsigned list)
{
    Candidate c = {{0, 0}, -1, 0};
    if (n.mb) {
        c.available = 1;
        c.ref = n.mb->ref[list][n.block];
        if (c.ref >= 0)
            c.mv = n.mb->mv[list][n.block];
    }
    return c;
}

static void motion_neighbours(const H264MbJob *j, unsigned list,
                              unsigned done, const Partition *p, Candidate n[3])
{
    int x = (int)p->x, y = (int)p->y;
    H264Neighbour c = motion_neighbour(j, x + (int)p->width, y - 1, done);
    if (!c.mb)
        c = motion_neighbour(j, x - 1, y - 1, done);
    n[0] = candidate(motion_neighbour(j, x - 1, y, done), list);
    n[1] = candidate(motion_neighbour(j, x, y - 1, done), list);
    n[2] = candidate(c, list);
}

static int median(int a, int b, int c)
{
    if (a > b) {
        int tmp = a;
        a = b;
        b = tmp;
    }
    return h264_clip(c, a, b);
}

static H264Mv predict(Candidate n[3], int ref, unsigned kind, unsigned part)
{
    H264Mv result;
    unsigned i, matches = 0, selected = 0;
    if (kind == H264_INTER16x8) {
        i = part ? 0 : 1;
        if (n[i].ref == ref)
            return n[i].mv;
    } else if (kind == H264_INTER8x16) {
        i = part ? 2 : 0;
        if (n[i].ref == ref)
            return n[i].mv;
    }
    if (n[0].available && !n[1].available && !n[2].available)
        return n[0].mv;
    for (i = 0; i < 3; ++i) {
        if (n[i].ref == ref) {
            selected = i;
            ++matches;
        }
    }
    if (matches == 1)
        return n[selected].mv;
    result.x = (int16_t)median(n[0].mv.x, n[1].mv.x, n[2].mv.x);
    result.y = (int16_t)median(n[0].mv.y, n[1].mv.y, n[2].mv.y);
    return result;
}

static const H264Reference *ref_picture(H264MbJob *j, unsigned list, int idx)
{
    const H264Reference *r = 0;
    if (idx >= 0 && (unsigned)idx < j->slice->refs[list])
        r = j->lists->ref[list][idx];
    if (!r || r->pic.non_existing) {
        if (!j->state->cabac.bits.error)
            j->state->cabac.bits.error = H264_MISSING;
        return 0;
    }
    return r;
}

static void fill_ref(H264MbJob *j, unsigned l, const Partition *p, int ref)
{
    unsigned x, y;
    const H264Reference *r = ref >= 0 ? ref_picture(j, l, ref) : 0;
    for (y = p->y; y < p->y + p->height; ++y) {
        for (x = p->x; x < p->x + p->width; ++x) {
            unsigned b = y * 4 + x;
            j->mb->ref[l][b] = (int8_t)ref;
            j->mb->ref_id[l][h264_quad(b)] = r ? r->pic.id : -1;
        }
    }
}

static unsigned fill_vector(H264Mb *mb, unsigned l, const Partition *p,
                            H264Mv mv, unsigned dx, unsigned dy)
{
    unsigned x, y, done = 0;
    for (y = p->y; y < p->y + p->height; ++y) {
        for (x = p->x; x < p->x + p->width; ++x) {
            unsigned b = y * 4 + x;
            mb->mv[l][b] = mv;
            mb->mvd[l][b][0] = (uint8_t)(dx > 32 ? 33 : dx);
            mb->mvd[l][b][1] = (uint8_t)(dy > 32 ? 33 : dy);
            done |= 1u << b;
        }
    }
    return done;
}

static int16_t wrap16(int value)
{
    unsigned u = (unsigned)value & 65535;
    return (int16_t)((int)(u & 32767) - (int)(u & 32768));
}

static int abs_val(int value)
{
    return value < 0 ? -value : value;
}

static int poc_diff(int32_t a, int32_t b)
{
    int64_t diff = (int64_t)a - b;
    return diff < -128 ? -128 : diff > 127 ? 127 : (int)diff;
}

static int min_ref(int a, int b)
{
    if (a < 0)
        return b;
    return b >= 0 && b < a ? b : a;
}

static void direct(H264MbJob *j, unsigned mask)
{
    const H264Reference *col_pic = ref_picture(j, 1, 0);
    const H264Mb *col;
    unsigned q, l;
    unsigned step = j->slice->sps->direct8 ? 2 : 1;
    int spatial_ref[2] = {-1, -1}, spatial_zero = 0;
    H264Mv spatial_mv[2] = {{0, 0}, {0, 0}};
    const Partition whole = {0, 0, 4, 4, 0, 4, 4};
    if (!col_pic || col_pic->pic.width != j->picture->width ||
        col_pic->pic.height != j->picture->height || !col_pic->pic.mb ||
        col_pic->pic.capacity <= j->addr) {
        j->state->cabac.bits.error = H264_MISSING;
        return;
    }
    col = col_pic->pic.mb_window_rows == 1 ? &col_pic->pic.mb[j->x_mbs] :
          col_pic->pic.mb_window_rows == 2 ? &col_pic->pic.mb_rows[j->y_mbs & 1][j->x_mbs] :
          &col_pic->pic.mb[j->addr];
    if (j->slice->spatial_direct) {
        for (l = 0; l < 2; ++l) {
            Candidate n[3];
            motion_neighbours(j, l, 0, &whole, n);
            spatial_ref[l] = min_ref(n[0].ref, min_ref(n[1].ref, n[2].ref));
            if (spatial_ref[l] >= 0)
                spatial_mv[l] = predict(n, spatial_ref[l], H264_B_DIRECT, 0);
        }
        spatial_zero = spatial_ref[0] < 0 && spatial_ref[1] < 0;
    }
    for (q = 0; q < 4; ++q) {
        unsigned x, y;
        if (!(mask & (1u << q)))
            continue;
        for (y = 0; y < 2; y += step) {
            for (x = 0; x < 2; x += step) {
                Partition p = {2 * (q & 1) + x, 2 * (q >> 1) + y,
                               step, step, 0, step, step};
                unsigned sample = h264_luma_raster(step == 2 ? 5 * q : 4 * q + 2 * y + x);
                unsigned col_list = col->ref[0][sample] >= 0 ? 0 : 1;
                int col_ref = col->ref[col_list][sample];
                H264Mv mv_col = col_ref < 0 ? zero_mv : col->mv[col_list][sample];
                int refs[2] = {0, 0};
                H264Mv vectors[2] = {{0, 0}, {0, 0}};
                if (j->slice->spatial_direct) {
                    unsigned col_zero = col_pic->long_index < 0 && col_ref == 0 &&
                        abs_val(mv_col.x) <= 1 && abs_val(mv_col.y) <= 1;
                    for (l = 0; l < 2; ++l) {
                        refs[l] = spatial_zero ? 0 : spatial_ref[l];
                        if (refs[l] > 0 || (refs[l] == 0 && !col_zero))
                            vectors[l] = spatial_mv[l];
                    }
                } else {
                    const H264Reference *ref0;
                    if (col_ref >= 0) {
                        int32_t id = col->ref_id[col_list][h264_quad(sample)];
                        unsigned r;
                        for (r = 0; r < j->slice->refs[0]; ++r) {
                            ref0 = j->lists->ref[0][r];
                            if (ref0 && ref0->pic.id == id)
                                break;
                        }
                        refs[0] = (int)r;
                    }
                    ref0 = ref_picture(j, 0, refs[0]);
                    if (ref0) {
                        int td = poc_diff(col_pic->pic.poc, ref0->pic.poc);
                        vectors[0] = mv_col;
                        if (td && ref0->long_index < 0) {
                            int tb = poc_diff(j->picture->poc, ref0->pic.poc);
                            int tx = (16384 + abs_val(td / 2)) / td;
                            int scale = h264_clip(h264_asr(tb * tx + 32, 6), -1024, 1023);
                            int vx = h264_asr(scale * mv_col.x + 128, 8);
                            int vy = h264_asr(scale * mv_col.y + 128, 8);
                            vectors[0].x = wrap16(vx);
                            vectors[0].y = wrap16(vy);
                            vectors[1].x = wrap16(vx - mv_col.x);
                            vectors[1].y = wrap16(vy - mv_col.y);
                        }
                    }
                }
                for (l = 0; l < 2; ++l) {
                    fill_ref(j, l, &p, refs[l]);
                    fill_vector(j->mb, l, &p, vectors[l], 0, 0);
                }
            }
        }
    }
}

void h264_skip_motion(H264MbJob *j)
{
    const Partition whole = {0, 0, 4, 4, 1, 4, 4};
    Candidate n[3];
    H264Mv mv = {0, 0};
    if (j->slice->type == H264_B) {
        j->mb->kind = H264_B_SKIP;
        j->mb->direct_mask = 15;
        direct(j, 15);
        return;
    }
    j->mb->kind = H264_P_SKIP;
    motion_neighbours(j, 0, 0, &whole, n);
    if (n[0].available && n[1].available &&
        !(n[0].ref == 0 && !n[0].mv.x && !n[0].mv.y) &&
        !(n[1].ref == 0 && !n[1].mv.x && !n[1].mv.y))
        mv = predict(n, 0, H264_P_SKIP, 0);
    fill_ref(j, 0, &whole, 0);
    fill_vector(j->mb, 0, &whole, mv, 0, 0);
}

static unsigned sub_type(H264MbJob *j)
{
    H264Cabac *c = &j->state->cabac;
    unsigned value;
    if (!j->slice->pps->cabac)
        return h264_ue_max(&c->bits, j->slice->type == H264_B ? 12 : 3);
    if (j->slice->type == H264_P) {
        if (h264_cabac_decision(c, 21))
            return 0;
        if (!h264_cabac_decision(c, 22))
            return 1;
        return 3 - h264_cabac_decision(c, 23);
    }
    if (!h264_cabac_decision(c, 36))
        return 0;
    if (!h264_cabac_decision(c, 37))
        return 1 + h264_cabac_decision(c, 39);
    if (!h264_cabac_decision(c, 38)) {
        value = h264_cabac_decision(c, 39) << 1;
        return 3 + value + h264_cabac_decision(c, 39);
    }
    if (h264_cabac_decision(c, 39))
        return 11 + h264_cabac_decision(c, 39);
    value = h264_cabac_decision(c, 39) << 1;
    return 7 + value + h264_cabac_decision(c, 39);
}

static int ref_condition(H264Neighbour n, unsigned l)
{
    return n.mb && !(n.mb->direct_mask & (1u << h264_quad(n.block))) &&
           n.mb->ref[l][n.block] > 0;
}

static int read_ref(H264MbJob *j, unsigned l, const Partition *p)
{
    H264Cabac *c = &j->state->cabac;
    int max = j->slice->refs[l] - 1, ref = 0;
    unsigned ctx;
    if (max <= 0)
        return 0;
    if (!j->slice->pps->cabac) {
        if (max == 1)
            return 1 - (int)h264_bit(&c->bits);
        return (int)h264_ue_max(&c->bits, (unsigned)max);
    }
    ctx = 54 + (unsigned)ref_condition(h264_neighbour(j, (int)p->x - 1, (int)p->y, 4), l) +
               2u * (unsigned)ref_condition(h264_neighbour(j, (int)p->x, (int)p->y - 1, 4), l);
    while (h264_cabac_decision(c, ctx)) {
        if (++ref > max) {
            c->bits.error = H264_INVALID;
            return 0;
        }
        ctx = ref == 1 ? 58 : 59;
    }
    return ref;
}

static int read_mvd(H264MbJob *j, unsigned list, const Partition *p, unsigned xy)
{
    H264Cabac *c = &j->state->cabac;
    H264Neighbour a, b;
    unsigned sum = 0, base = 40 + 7 * xy, mag, sign;
    if (!j->slice->pps->cabac)
        return h264_se_range(&c->bits, -32768, 32767);
    a = h264_neighbour(j, (int)p->x - 1, (int)p->y, 4);
    b = h264_neighbour(j, (int)p->x, (int)p->y - 1, 4);
    if (a.mb)
        sum += a.mb->mvd[list][a.block][xy];
    if (b.mb)
        sum += b.mb->mvd[list][b.block][xy];
    if (!h264_cabac_decision(c, base + (sum > 32 ? 2 : sum > 2 ? 1 : 0)))
        return 0;
    mag = 1;
    while (mag < 9 && h264_cabac_decision(c, base + 2 + (mag < 4 ? mag : 4)))
        ++mag;
    if (mag == 9)
        mag += h264_cabac_egk(c, 3);
    sign = h264_cabac_bypass(c);
    if (mag > 32767u + sign) {
        c->bits.error = H264_INVALID;
        return 0;
    }
    return sign ? -(int)mag : (int)mag;
}

void h264_motion(H264MbJob *j, unsigned type, unsigned *allow8)
{
    /* Table 7-14: each mask uses bit 0 for List0 and bit 1 for List1. */
    static const uint8_t b_lists[9][2] = {
        {1,1},{2,2},{1,2},{2,1},{1,3},{2,3},{3,1},{3,2},{3,3}
    };
    /* Tables 7-17 and 7-18: width and height are in 4x4 blocks. */
    static const uint8_t b_sub[13][3] = {
        {2,2,0},{2,2,1},{2,2,2},{2,2,3},{2,1,1},{1,2,1},{2,1,2},
        {1,2,2},{2,1,3},{1,2,3},{1,1,1},{1,1,2},{1,1,3}
    };
    static const uint8_t p_sub[4][2] = {{2,2},{2,1},{1,2},{1,1}};
    H264Mb *mb = j->mb;
    unsigned b = j->slice->type == H264_B;
    unsigned count = 1, i, l, done;
    Partition parts[4];
    parts[0] = (Partition){0, 0, 4, 4, 1, 4, 4};
    *allow8 = 1;
    if (b && type == 0) {
        mb->kind = H264_B_DIRECT;
        mb->direct_mask = 15;
        *allow8 = j->slice->sps->direct8;
        direct(j, 15);
        return;
    }
    if ((b && type == 22) || (!b && type >= 3)) {
        count = 4;
        mb->kind = H264_INTER8;
        for (i = 0; i < 4; ++i) {
            unsigned sub = sub_type(j);
            Partition p = {2 * (i & 1), 2 * (i >> 1), 2, 2, 1, 2, 2};
            j->state->residual.sub_mb_type[i] = (uint8_t)sub;
            p.sub_width = b ? b_sub[sub][0] : p_sub[sub][0];
            p.sub_height = b ? b_sub[sub][1] : p_sub[sub][1];
            p.lists = b ? b_sub[sub][2] : 1;
            if (!p.lists)
                mb->direct_mask |= (uint8_t)(1u << i);
            if (p.sub_width < 2 || p.sub_height < 2 ||
                (!p.lists && !j->slice->sps->direct8))
                *allow8 = 0;
            parts[i] = p;
        }
        if (mb->direct_mask)
            direct(j, mb->direct_mask);
    } else if ((b && type >= 4) || (!b && type != 0)) {
        unsigned vertical = b ? type & 1 : type == 2;
        const uint8_t *lists = b ? b_lists[(type - 4) >> 1] : b_lists[0];
        unsigned w = vertical ? 2 : 4, h = vertical ? 4 : 2;
        count = 2;
        mb->kind = vertical ? H264_INTER8x16 : H264_INTER16x8;
        parts[0] = (Partition){0, 0, w, h, lists[0], w, h};
        parts[1] = (Partition){vertical ? 2 : 0, vertical ? 0 : 2, w, h, lists[1], w, h};
    } else {
        mb->kind = H264_INTER16;
        parts[0].lists = b ? type : 1;
    }

    for (l = 0; l < (b ? 2u : 1u); ++l) {
        for (i = 0; i < count; ++i) {
            Partition *p = &parts[i];
            if (p->lists & (1u << l)) {
                int ref = !b && type == 4 ? 0 : read_ref(j, l, p);
                fill_ref(j, l, p, ref);
            }
        }
    }
    for (l = 0; l < (b ? 2u : 1u); ++l) {
        done = 0;
        for (i = 0; i < count; ++i) {
            const Partition *p = &parts[i];
            unsigned x, y;
            int ref = mb->ref[l][p->y * 4 + p->x];
            for (y = p->y; y < p->y + p->height; y += p->sub_height) {
                for (x = p->x; x < p->x + p->width; x += p->sub_width) {
                    Partition sub = {x, y, p->sub_width, p->sub_height, 0, 0, 0};
                    if (p->lists & (1u << l)) {
                        Candidate n[3];
                        H264Mv mv;
                        int dx = read_mvd(j, l, &sub, 0);
                        int dy = read_mvd(j, l, &sub, 1);
                        motion_neighbours(j, l, done, &sub, n);
                        mv = predict(n, ref, mb->kind, i);
                        mv.x = wrap16(mv.x + dx);
                        mv.y = wrap16(mv.y + dy);
                        done |= fill_vector(mb, l, &sub, mv, (unsigned)abs_val(dx),
                                            (unsigned)abs_val(dy));
                    } else {
                        unsigned a, k;
                        for (k = y; k < y + sub.height; ++k)
                            for (a = x; a < x + sub.width; ++a)
                                done |= 1u << (4 * k + a);
                    }
                }
            }
        }
    }
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
