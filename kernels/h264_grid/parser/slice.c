// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("O2")
#endif

/* Table 9-4(a), indexed by codeNum. */
static const uint8_t cbp_vlc[2][48] = {
    {0,16,1,2,4,8,32,3,5,10,12,15,47,7,11,13,14,6,9,31,35,37,42,44,
     33,34,36,40,39,43,45,46,17,18,20,24,19,21,26,28,23,27,29,30,22,25,38,41},
    {47,31,15,0,23,27,29,30,7,11,13,14,39,43,45,46,16,3,5,10,12,19,21,26,
     28,35,37,42,44,1,2,4,8,17,18,20,24,6,9,22,25,32,33,34,36,40,38,41}
};

static int is_nxn(const H264Mb *mb)
{
    return mb->kind == H264_I4 || mb->kind == H264_I8;
}

static unsigned intra_type(H264Cabac *c, unsigned base, unsigned is_i,
                           unsigned neighbour_ctx)
{
    unsigned luma, chroma = 0, mode, high;
    if (!h264_cabac_decision(c, base + neighbour_ctx))
        return 0;
    if (h264_cabac_terminate(c))
        return 25;
    luma = h264_cabac_decision(c, base + (is_i ? 3 : 1));
    if (h264_cabac_decision(c, base + (is_i ? 4 : 2)))
        chroma = 1 + h264_cabac_decision(c, base + (is_i ? 5 : 2));
    high = h264_cabac_decision(c, base + (is_i ? 6 : 3));
    mode = 2 * high + h264_cabac_decision(c, base + (is_i ? 7 : 3));
    return 1 + 12 * luma + 4 * chroma + mode;
}

static unsigned mb_type(H264MbJob *j, const H264Mb *a, const H264Mb *b)
{
    H264Cabac *c = &j->state->cabac;
    unsigned type = j->slice->type, prefix, i;
    if (!j->slice->pps->cabac)
        return h264_ue_max(&c->bits, type == H264_I ? 25 : type == H264_P ? 30 : 48);
    if (type == H264_I)
        return intra_type(c, 3, 1, (a && !is_nxn(a)) + (b && !is_nxn(b)));
    if (type == H264_P) {
        if (h264_cabac_decision(c, 14))
            return 5 + intra_type(c, 17, 0, 0);
        if (h264_cabac_decision(c, 15))
            return 2 - h264_cabac_decision(c, 17);
        return 3 * h264_cabac_decision(c, 16);
    }
    if (!h264_cabac_decision(c, 27 + (a && a->kind != H264_B_DIRECT && a->kind != H264_B_SKIP)
                                 + (b && b->kind != H264_B_DIRECT && b->kind != H264_B_SKIP)))
        return 0;
    if (!h264_cabac_decision(c, 30))
        return 1 + h264_cabac_decision(c, 32);
    prefix = h264_cabac_decision(c, 31);
    for (i = 0; i < 3; ++i)
        prefix = (prefix << 1) | h264_cabac_decision(c, 32);
    if (prefix < 8)
        return 3 + prefix;
    if (prefix == 13)
        return 23 + intra_type(c, 32, 0, 0);
    if (prefix == 14)
        return 11;
    if (prefix == 15)
        return 22;
    return 2 * prefix - 4 + h264_cabac_decision(c, 32);
}

static unsigned transform8(H264MbJob *j, const H264Mb *a, const H264Mb *b)
{
    H264Cabac *c = &j->state->cabac;
    return j->slice->pps->cabac ?
        h264_cabac_decision(c, 399 + (a && a->transform8) + (b && b->transform8)) :
        h264_bit(&c->bits);
}

static int intra_mode(H264MbJob *j, int x, int y)
{
    H264Cabac *c = &j->state->cabac;
    H264Neighbour a = h264_neighbour(j, x - 1, y, 4);
    H264Neighbour b = h264_neighbour(j, x, y - 1, 4);
    int pred = 2, mode;
    if (a.mb && b.mb &&
        !(j->slice->pps->constrained_intra &&
          (a.mb->kind > H264_PCM || b.mb->kind > H264_PCM))) {
        int left = is_nxn(a.mb) ? a.mb->intra_mode[a.block] : 2;
        int top = is_nxn(b.mb) ? b.mb->intra_mode[b.block] : 2;
        pred = left < top ? left : top;
    }
    if (j->slice->pps->cabac) {
        unsigned i;
        if (h264_cabac_decision(c, 68))
            return pred;
        mode = 0;
        for (i = 0; i < 3; ++i)
            mode |= (int)(h264_cabac_decision(c, 69) << i);
    } else {
        if (h264_bit(&c->bits))
            return pred;
        mode = (int)h264_u(&c->bits, 3);
    }
    return mode + (mode >= pred);
}

static unsigned intra_chroma(H264MbJob *j, const H264Mb *a, const H264Mb *b)
{
    H264Cabac *c = &j->state->cabac;
    unsigned ctx = 64 + (a && a->chroma_mode > 0) + (b && b->chroma_mode > 0);
    unsigned mode = 1;
    if (!j->slice->pps->cabac)
        return h264_ue_max(&c->bits, 3);
    if (!h264_cabac_decision(c, ctx))
        return 0;
    while (mode < 3 && h264_cabac_decision(c, 67))
        ++mode;
    return mode;
}

static void intra(H264MbJob *j, unsigned type, const H264Mb *a, const H264Mb *b)
{
    H264Mb *mb = j->mb;
    if (type != 0) {
        unsigned code = type - 1;
        mb->kind = H264_I16;
        mb->intra16 = (int8_t)(code & 3);
        mb->cbp = (uint8_t)((code / 4 % 3) * 16 + (code >= 12 ? 15 : 0));
    } else {
        unsigned i, step;
        mb->transform8 = (uint8_t)(j->slice->pps->transform8 && transform8(j, a, b));
        mb->kind = mb->transform8 ? H264_I8 : H264_I4;
        step = mb->transform8 ? 4 : 1;
        for (i = 0; i < 16; i += step) {
            unsigned r = h264_luma_raster(i);
            int mode = intra_mode(j, (int)(r & 3), (int)(r >> 2));
            unsigned k;
            for (k = 0; k < step; ++k)
                mb->intra_mode[h264_luma_raster(i + k)] = (int8_t)mode;
        }
    }
    mb->chroma_mode = (int8_t)intra_chroma(j, a, b);
}

static unsigned luma_cbp_context(H264Neighbour n)
{
    return n.mb && n.mb->kind != H264_PCM && !(n.mb->cbp & (1u << n.block));
}

static unsigned coded_pattern(H264MbJob *j, const H264Mb *a, const H264Mb *b)
{
    H264Cabac *c = &j->state->cabac;
    unsigned q, ctx;
    unsigned ca = a ? a->cbp >> 4 : 0, cb = b ? b->cbp >> 4 : 0;
    if (!j->slice->pps->cabac)
        return cbp_vlc[is_nxn(j->mb)][h264_ue_max(&c->bits, 47)];
    for (q = 0; q < 4; ++q) {
        int x = (int)(q & 1), y = (int)(q >> 1);
        ctx = luma_cbp_context(h264_neighbour(j, x - 1, y, 2)) +
              2 * luma_cbp_context(h264_neighbour(j, x, y - 1, 2));
        j->mb->cbp |= (uint8_t)(h264_cabac_decision(c, 73 + ctx) << q);
    }
    ctx = (ca != 0) + 2 * (cb != 0);
    if (h264_cabac_decision(c, 77 + ctx)) {
        ctx = (ca == 2) + 2 * (cb == 2);
        j->mb->cbp |= (uint8_t)((1 + h264_cabac_decision(c, 81 + ctx)) << 4);
    }
    return j->mb->cbp;
}

static int qp_delta(H264MbJob *j)
{
    H264Cabac *c = &j->state->cabac;
    unsigned ctx = 60 + j->state->prev_delta_nonzero, value = 0;
    if (!j->slice->pps->cabac)
        return h264_se_range(&c->bits, -26, 25);
    while (h264_cabac_decision(c, ctx)) {
        if (++value > 52) {
            c->bits.error = H264_INVALID;
            return 0;
        }
        ctx = value == 1 ? 62 : 63;
    }
    if (value == 51) {
        c->bits.error = H264_INVALID;
        return 0;
    }
    return value & 1 ? (int)(value + 1) / 2 : -(int)(value / 2);
}

static int nc(H264Neighbour a, H264Neighbour b, unsigned plane)
{
    if (a.mb && b.mb)
        return (a.mb->nz[plane + a.block] + b.mb->nz[plane + b.block] + 1) >> 1;
    if (a.mb)
        return a.mb->nz[plane + a.block];
    return b.mb ? b.mb->nz[plane + b.block] : 0;
}

static int residual_block(H264MbJob *j, unsigned cat, unsigned count,
                          unsigned plane, unsigned block, unsigned dc, int16_t *levels)
{
    unsigned width = plane ? 2 : 4;
    int x = (int)(block % width), y = (int)(block / width);
    H264Neighbour a = h264_neighbour(j, x - 1, y, width);
    H264Neighbour b = h264_neighbour(j, x, y - 1, width);
    H264Cabac *c = &j->state->cabac;
    if (!j->slice->pps->cabac) {
        unsigned stride = cat == 2 && j->mb->transform8 ? 4 : 1;
        return h264_cavlc_residual(&c->bits, cat == 3 ? -1 : nc(a, b, plane),
                                   (int)count, levels, stride);
    }
    {
        unsigned is_intra = j->mb->kind <= H264_PCM;
        unsigned ca = is_intra, cb = is_intra;
        if (dc) {
            if (a.mb)
                ca = (a.mb->dc_mask & dc) != 0;
            if (b.mb)
                cb = (b.mb->dc_mask & dc) != 0;
        } else {
            if (a.mb)
                ca = a.mb->nz[plane + a.block] != 0;
            if (b.mb)
                cb = b.mb->nz[plane + b.block] != 0;
        }
        return h264_cabac_residual(c, cat, ca + 2 * cb, count, levels);
    }
}

static void residual(H264MbJob *j)
{
    H264Mb *mb = j->mb;
    int16_t *level = j->state->residual.level;
    unsigned q, i, plane;
    unsigned intra16 = mb->kind == H264_I16;
    if (intra16 && residual_block(j, 0, 16, 0, 0, 1, level + 384))
        mb->dc_mask = 1;
    for (q = 0; q < 4; ++q) {
        if (!(mb->cbp & (1u << q)))
            continue;
        if (mb->transform8 && j->slice->pps->cabac) {
            int n = h264_cabac_residual(&j->state->cabac, 5, 0, 64, level + 64 * q);
            for (i = 0; i < 4; ++i)
                mb->nz[h264_luma_raster(4 * q + i)] = (uint8_t)n;
        } else {
            if (mb->transform8)
                h264_zero(level + 64 * q, 64 * sizeof(int16_t));
            for (i = 0; i < 4; ++i) {
                unsigned raster = h264_luma_raster(4 * q + i);
                unsigned offset = 64 * q + (mb->transform8 ? i : 16 * i);
                int n = residual_block(j, intra16 ? 1 : 2, 16 - intra16,
                                       0, raster, 0, level + offset + intra16);
                mb->nz[raster] = (uint8_t)n;
            }
        }
    }
    if (mb->cbp & 48) {
        for (plane = 0; plane < 2; ++plane) {
            unsigned mask = 2u << plane;
            if (residual_block(j, 3, 4, 16 + 4 * plane, 0, mask, level + 400 + 4 * plane))
                mb->dc_mask |= (uint8_t)mask;
        }
    }
    if (mb->cbp & 32) {
        for (plane = 0; plane < 2; ++plane) {
            for (i = 0; i < 4; ++i) {
                int n = residual_block(j, 4, 15, 16 + 4 * plane, i, 0,
                                       level + 257 + 64 * plane + 16 * i);
                mb->nz[16 + 4 * plane + i] = (uint8_t)n;
            }
        }
    }
}

static unsigned pcm(H264MbJob *j)
{
    H264Cabac *c = &j->state->cabac;
    uint32_t start = h264_bits_pos(&c->bits);
    unsigned i, raw_bits;
    H264Mb *mb = j->mb;
    mb->kind = H264_PCM;
    mb->qp = 0;
    mb->cbp = 47;
    mb->dc_mask = 7;
    for (i = 0; i < 24; ++i)
        mb->nz[i] = 16;
    while (!c->bits.error && (h264_bits_pos(&c->bits) & 7u)) {
        if (h264_bit(&c->bits))
            c->bits.error = H264_INVALID;
    }
    h264_read_bytes_aligned(&c->bits, j->state->residual.pcm, H264_PCM_SAMPLES);
    raw_bits = h264_bits_pos(&c->bits) - start;
    if (j->slice->pps->cabac)
        h264_cabac_restart(c);
    return raw_bits;
}

static void reset_mb(H264MbJob *j)
{
    unsigned i;
    H264Mb *mb = j->mb;
    h264_zero(mb, sizeof(*mb));
    mb->chroma_mode = mb->intra16 = -1;
    {
        uint32_t *im = (uint32_t *)mb->intra_mode;
        im[0] = im[1] = im[2] = im[3] = 0xffffffffu;
        uint32_t *rf0 = (uint32_t *)mb->ref[0];
        rf0[0] = rf0[1] = rf0[2] = rf0[3] = 0xffffffffu;
        uint32_t *rf1 = (uint32_t *)mb->ref[1];
        rf1[0] = rf1[1] = rf1[2] = rf1[3] = 0xffffffffu;
        for (i = 0; i < 4; ++i) {
            mb->ref_id[0][i] = -1;
            mb->ref_id[1][i] = -1;
        }
    }
    j->state->residual.mb_type = 0;
    j->state->residual.sub_mb_type[0] = 255;
    j->state->residual.sub_mb_type[1] = 255;
    j->state->residual.sub_mb_type[2] = 255;
    j->state->residual.sub_mb_type[3] = 255;
}

static unsigned skip_condition(const H264Mb *mb)
{
    return mb && mb->kind != H264_P_SKIP && mb->kind != H264_B_SKIP;
}

static unsigned decode_mb(H264MbJob *j, unsigned skip, const H264Mb *a, const H264Mb *b)
{
    static const unsigned intra_base[] = {5, 23, 0};
    H264SliceState *state = j->state;
    H264Mb *mb = j->mb;
    unsigned type, base, allow8 = 0;
    int delta = 0;
    mb->qp = state->qp;
    if (skip) {
        state->residual.mb_type = 255;
        h264_skip_motion(j);
    } else {
        type = mb_type(j, a, b);
        base = intra_base[j->slice->type];
        state->residual.mb_type = (uint8_t)type;
        if (type == base + 25) {
            state->prev_delta_nonzero = 0;
            return pcm(j);
        }
        if (type >= base)
            intra(j, type - base, a, b);
        else
            h264_motion(j, type, &allow8);
        if (mb->kind != H264_I16)
            mb->cbp = (uint8_t)coded_pattern(j, a, b);
        if (allow8 && j->slice->pps->transform8 && (mb->cbp & 15))
            mb->transform8 = (uint8_t)transform8(j, a, b);
        if (mb->cbp || mb->kind == H264_I16) {
            delta = qp_delta(j);
            mb->qp = state->qp = (uint8_t)((state->qp + delta + 52) % 52);
            residual(j);
        }
    }
    state->prev_delta_nonzero = delta != 0;
    return 0;
}

H264Status h264_decode_slice(const H264Slice *s, H264Bits b, const H264Picture *p,
                             uint32_t limit, const H264Lists *lists, H264SliceState *state,
                             H264Emit emit, void *opaque, H264SliceStats *stats)
{
    H264Cabac *c = &state->cabac;
    unsigned W = p->width;
    unsigned init_y = s->first_mb / W;
    unsigned init_x = s->first_mb - init_y * W;
    H264MbJob job = {s, p, lists, state, 0, 0, 0, 0, 0, s->first_mb, init_x, init_y};
    unsigned is_cabac = s->pps->cabac, has_skip = s->type != H264_I;
    unsigned skipped = 0, need_run = has_skip, done = 0;
    uint32_t start, pcm_bits = 0, first_mb = s->first_mb;
    h264_zero(stats, sizeof(*stats));
    if (!p->mb || p->capacity < limit)
        return H264_SPACE;
    if (limit > (uint32_t)W * p->height || first_mb >= limit)
        return H264_INVALID;
    c->bits = b;
    c->bins = 0;
    state->qp = s->qp;
    state->prev_delta_nonzero = 0;
    if (is_cabac) {
        while (!c->bits.error && (h264_bits_pos(&c->bits) & 7u)) {
            if (!h264_bit(&c->bits))
                c->bits.error = H264_INVALID;
        }
        start = h264_bits_pos(&c->bits);
        h264_cabac_init(c, s);
    } else {
        start = h264_bits_pos(&c->bits);
    }
    while (job.addr < limit && !c->bits.error && !done) {
        H264Mb *cur_row, *top_row;
        if (p->mb_window_rows == 2) {
            cur_row = p->mb_rows[job.y_mbs & 1u];
            top_row = p->mb_rows[(job.y_mbs & 1u) ^ 1u];
        } else if (p->mb_window_rows == 1) {
            cur_row = p->mb;
            top_row = 0;
        } else {
            cur_row = p->mb + (uint32_t)job.y_mbs * W;
            top_row = job.y_mbs ? cur_row - W : 0;
        }
        job.mb = cur_row + job.x_mbs;
        job.mb_left = (job.x_mbs > 0 && job.addr > first_mb) ? cur_row + (job.x_mbs - 1u) : 0;
        if (job.y_mbs > 0 && top_row) {
            uint32_t top_addr = job.addr - W;
            job.mb_top = top_addr >= first_mb ? top_row + job.x_mbs : 0;
            job.mb_topleft = (job.x_mbs > 0 && top_addr > first_mb) ? top_row + (job.x_mbs - 1u) : 0;
            job.mb_topright = (job.x_mbs + 1u < W && top_addr + 1u >= first_mb) ? top_row + (job.x_mbs + 1u) : 0;
        } else {
            job.mb_top = 0;
            job.mb_topleft = 0;
            job.mb_topright = 0;
        }
        const H264Mb *a = job.mb_left;
        const H264Mb *b_mb = job.mb_top;
        unsigned skip = 0;
        if (is_cabac) {
            if (has_skip) {
                unsigned ctx = s->type == H264_B ? 24 : 11;
                skip = h264_cabac_decision(c, ctx + skip_condition(a) + skip_condition(b_mb));
            }
        } else {
            if (need_run) {
                skipped = h264_ue_max(&c->bits, limit - job.addr);
                need_run = 0;
            }
            if (skipped) {
                --skipped;
                skip = 1;
            } else {
                if (!h264_more(&c->bits)) {
                    c->bits.error = H264_INVALID;
                    break;
                }
                need_run = has_skip;
            }
        }
        reset_mb(&job);
        pcm_bits += decode_mb(&job, skip, a, b_mb);
        if (!c->bits.error) {
            if (emit)
                emit(opaque, job.addr, job.mb, &state->residual);
            stats->macroblocks++;
            done = is_cabac ? h264_cabac_terminate(c) :
                             !skipped && !h264_more(&c->bits);
        }
        ++job.addr;
        if (++job.x_mbs == W) {
            job.x_mbs = 0;
            ++job.y_mbs;
        }
    }
    stats->bins = c->bins;
    stats->coded_bits = h264_bits_pos(&c->bits) - start - (is_cabac ? pcm_bits : 0);
    if (c->bits.error)
        return c->bits.error;
    if (!done || !stats->macroblocks)
        return H264_INVALID;
    return is_cabac ? H264_OK : h264_trailing(&c->bits);
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
