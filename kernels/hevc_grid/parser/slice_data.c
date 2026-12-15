// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

static unsigned tile_index(const uint32_t *axis, unsigned count, unsigned coord)
{
    unsigned i = 0;
    while (i + 1 < count && coord >= axis[i + 1])
        ++i;
    return i;
}

void hevc_tile_bounds(const HevcSlice *s, uint32_t rs, uint32_t b[4])
{
    const HevcPps *p = s->pps;
    unsigned x = tile_index(s->col, p->cols, rs % s->sps->cols);
    unsigned y = tile_index(s->row, p->rows, rs / s->sps->cols);
    b[0] = s->col[x];
    b[1] = s->col[x + 1];
    b[2] = s->row[y];
    b[3] = s->row[y + 1];
}

uint32_t hevc_rs_to_ts(const HevcSlice *s, uint32_t rs)
{
    uint32_t cols = s->sps->cols, x = rs % cols, y = rs / cols;
    uint32_t b[4];
    hevc_tile_bounds(s, rs, b);
    return b[2] * cols + (b[3] - b[2]) * b[0] +
           (y - b[2]) * (b[1] - b[0]) + x - b[0];
}

uint32_t hevc_ts_to_rs(const HevcSlice *s, uint32_t ts)
{
    const HevcPps *p = s->pps;
    unsigned cols = s->sps->cols;
    unsigned tile_y = tile_index(s->row, p->rows, ts / cols);
    unsigned top = s->row[tile_y], height = s->row[tile_y + 1] - top;
    unsigned tile_x = tile_index(s->col, p->cols, (ts - top * cols) / height);
    unsigned left = s->col[tile_x], width = s->col[tile_x + 1] - left;
    unsigned local = ts - top * cols - left * height;
    return (top + local / width) * cols + left + local % width;
}

uint32_t hevc_wpp_source(const HevcSlice *s, uint32_t ts)
{
    if (!s->pps->wpp || ts >= s->sps->cols * s->sps->rows)
        return HEVC_NO_CTU;
    uint32_t rs = hevc_ts_to_rs(s, ts), b[4], cols = s->sps->cols;
    hevc_tile_bounds(s, rs, b);
    if (rs % cols != b[0] || rs / cols == b[2] || b[1] - b[0] < 2)
        return HEVC_NO_CTU;
    uint32_t src = rs - cols + 1;
    return hevc_rs_to_ts(s, src) >= hevc_rs_to_ts(s, s->independent_address) ?
           src : HEVC_NO_CTU;
}

HevcCell *hevc_cell(const HevcJob *j, unsigned x, unsigned y)
{
    unsigned stride = (j->slice->sps->width + 3) >> 2;
    unsigned mask = (1u << (j->slice->sps->ctb - 1)) - 1;
    return &j->picture.cell[((y >> 2) & mask) * stride + (x >> 2)];
}

const HevcCell *hevc_neighbor(const HevcJob *j, int x, int y)
{
    const HevcSps *s = j->slice->sps;
    if (x < 0 || y < 0 || (unsigned)x >= s->width || (unsigned)y >= s->height)
        return NULL;
    unsigned cx = (unsigned)x >> s->ctb, cy = (unsigned)y >> s->ctb;
    unsigned current_x = j->x0 >> s->ctb, current_y = j->y0 >> s->ctb;
    if (cx < j->row_start || cx >= j->row_end || cy < j->tile_top ||
        cy > current_y || (cy == current_y && cx > current_x))
        return NULL;
    unsigned width = j->row_end - j->row_start;
    uint32_t ts = j->next_ts - (current_y - cy) * width - current_x + cx;
    if (ts < j->independent_ts)
        return NULL;
    const HevcCell *cell = hevc_cell(j, x, y);
    return cell->ready ? cell : NULL;
}

static unsigned sao_type(HevcCabac *c)
{
    return hevc_cabac_decision(c, H_SAO_TYPE) ? 1 + hevc_cabac_bypass(c) : 0;
}

static HevcCtu *ctu_state(const HevcJob *j, uint32_t rs)
{
    return &j->picture.ctu[rs % (2 * j->slice->sps->cols)];
}

static void sao(HevcJob *j, HevcSao *a)
{
    HevcCabac *c = &j->cabac;
    const HevcSlice *s = j->slice;
    uint32_t cols = s->sps->cols;
    uint32_t x = j->rs % cols, y = j->rs / cols;
    int left = x > j->row_start && j->rs > s->independent_address;
    int above = y > j->tile_top && j->rs - cols >= s->independent_address;
    if (left && hevc_cabac_decision(c, H_SAO_MERGE)) {
        hevc_copy(a, &ctu_state(j, j->rs - 1)->sao, sizeof(*a));
        a->merge = 1;
    } else if (above && hevc_cabac_decision(c, H_SAO_MERGE)) {
        hevc_copy(a, &ctu_state(j, j->rs - cols)->sao, sizeof(*a));
        a->merge = 2;
    } else {
        for (unsigned comp = 0; comp < 3; ++comp) {
            if (!s->sao[comp != 0])
                continue;
            a->type[comp] = comp == 2 ? a->type[1] : sao_type(c);
            if (!a->type[comp])
                continue;
            for (unsigned i = 0; i < 4; ++i)
                a->offset[comp][i] = hevc_unary(c, 7);
            if (a->type[comp] == 1) {
                for (unsigned i = 0; i < 4; ++i)
                    if (a->offset[comp][i] && hevc_cabac_bypass(c))
                        a->offset[comp][i] = -a->offset[comp][i];
                a->band[comp] = hevc_bypass_bits(c, 5);
            } else {
                a->offset[comp][2] = -a->offset[comp][2];
                a->offset[comp][3] = -a->offset[comp][3];
                a->eo[comp] = comp == 2 ? a->eo[1] : hevc_bypass_bits(c, 2);
            }
        }
    }
}

static unsigned part_mode(HevcJob *j, const HevcCu *cu)
{
    const HevcSps *s = j->slice->sps;
    HevcCabac *c = &j->cabac;
    if (hevc_cabac_decision(c, H_PART))
        return HEVC_2Nx2N;
    if (cu->pred == HEVC_INTRA)
        return HEVC_NxN;
    unsigned horizontal = hevc_cabac_decision(c, H_PART + 1);
    if (cu->log2_size == s->min_cb) {
        if (horizontal)
            return HEVC_2NxN;
        if (cu->log2_size == 3 || hevc_cabac_decision(c, H_PART + 2))
            return HEVC_Nx2N;
        return HEVC_NxN;
    }
    if (!s->amp || hevc_cabac_decision(c, H_PART + 3))
        return horizontal ? HEVC_2NxN : HEVC_Nx2N;
    unsigned side = hevc_cabac_bypass(c);
    return horizontal ? HEVC_2NxnU + side : HEVC_nLx2N + side;
}

static unsigned intra_mode(const HevcJob *j, unsigned x, unsigned y, unsigned prev,
                           unsigned mode)
{
    const HevcCell *l = hevc_neighbor(j, (int)x - 1, y);
    const HevcCell *a = y == j->y0 ? NULL : hevc_neighbor(j, x, (int)y - 1);
    unsigned left = l && l->intra ? l->mode : 1;
    unsigned above = a && a->intra ? a->mode : 1;
    unsigned cand[3] = {left, above, 0};
    if (left == above) {
        if (left < 2) {
            cand[0] = 0;
            cand[1] = 1;
            cand[2] = 26;
        } else {
            cand[1] = 2 + ((left + 29) & 31);
            cand[2] = 2 + ((left - 1) & 31);
        }
    } else if (left == 0 || above == 0) {
        cand[2] = left == 1 || above == 1 ? 26 : 1;
    }
    if (prev)
        return cand[mode];
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned k = i + 1; k < 3; ++k)
            if (cand[i] > cand[k]) {
                unsigned t = cand[i];
                cand[i] = cand[k];
                cand[k] = t;
            }
    for (unsigned i = 0; i < 3; ++i)
        mode += mode >= cand[i];
    return mode;
}

static void intra_predict(HevcJob *j, HevcCu *cu)
{
    HevcCabac *c = &j->cabac;
    unsigned split = cu->part == HEVC_NxN;
    unsigned n = 1u << (cu->log2_size - split);
    cu->pu_count = split ? 4 : 1;
    unsigned prev[4];
    for (unsigned i = 0; i < cu->pu_count; ++i)
        prev[i] = hevc_cabac_decision(c, H_INTRA_PREV);
    for (unsigned i = 0; i < cu->pu_count; ++i) {
        unsigned x = cu->x + (i & 1) * n, y = cu->y + (i >> 1) * n;
        unsigned code = prev[i] ? hevc_unary(c, 2) : hevc_bypass_bits(c, 5);
        unsigned mode = intra_mode(j, x, y, prev[i], code);
        cu->pu[i].luma_mode = mode;
        unsigned nx = n >> 2;
        for (unsigned by = y; by < y + n; by += 4) {
            HevcCell *row = hevc_cell(j, x, by);
            for (unsigned kx = 0; kx < nx; ++kx) {
                row[kx].intra = 1;
                row[kx].mode = mode;
                row[kx].ready = 1;
            }
        }
    }
    static const uint8_t fixed[4] = {0, 26, 10, 1};
    unsigned chroma = cu->pu[0].luma_mode;
    if (hevc_cabac_decision(c, H_CHROMA_MODE)) {
        unsigned explicit = fixed[hevc_bypass_bits(c, 2)];
        chroma = explicit == chroma ? 34 : explicit;
    }
    for (unsigned i = 0; i < cu->pu_count; ++i)
        cu->pu[i].chroma_mode = chroma;
}

static void inter_predict(HevcJob *j, HevcCu *cu, unsigned depth)
{
    unsigned n = 1u << cu->log2_size, x = cu->x, y = cu->y;
    if (cu->part == HEVC_2Nx2N) {
        cu->pu_count = 1;
        hevc_motion(j, cu, 0, x, y, n, n, depth);
    } else if (cu->part == HEVC_NxN) {
        cu->pu_count = 4;
        for (unsigned i = 0; i < 4; ++i)
            hevc_motion(j, cu, i, x + (i & 1) * n / 2, y + (i >> 1) * n / 2,
                        n / 2, n / 2, depth);
    } else {
        cu->pu_count = 2;
        unsigned part = cu->part;
        if (part == HEVC_2NxN || part == HEVC_2NxnU || part == HEVC_2NxnD) {
            unsigned h = part == HEVC_2NxN ? n / 2 : part == HEVC_2NxnU ? n / 4 : 3 * n / 4;
            hevc_motion(j, cu, 0, x, y, n, h, depth);
            hevc_motion(j, cu, 1, x, y + h, n, n - h, depth);
        } else {
            unsigned w = part == HEVC_Nx2N ? n / 2 : part == HEVC_nLx2N ? n / 4 : 3 * n / 4;
            hevc_motion(j, cu, 0, x, y, w, n, depth);
            hevc_motion(j, cu, 1, x + w, y, n - w, n, depth);
        }
    }
}

static void init_qg(HevcJob *j, const HevcCu *cu)
{
    unsigned mask = (1u << (j->slice->sps->ctb - j->slice->pps->qp_depth)) - 1;
    uint32_t x = cu->x & ~mask, y = cu->y & ~mask;
    if (x == j->qg_x && y == j->qg_y)
        return;
    j->qg_x = x;
    j->qg_y = y;
    j->qg_prev = j->qp;
    j->qg_coded = 0;
    j->qg_delta = 0;
    unsigned a = j->qg_prev, b = j->qg_prev;
    if (x > j->x0)
        a = hevc_cell(j, x - 1, y)->qp;
    if (y > j->y0)
        b = hevc_cell(j, x, y - 1)->qp;
    j->qg_pred = (a + b + 1) >> 1;
    j->qp = j->qg_pred;
}

static void delta_qp(HevcJob *j)
{
    if (!j->slice->pps->qp_delta || j->qg_coded)
        return;
    HevcCabac *c = &j->cabac;
    unsigned n = hevc_cabac_decision(c, H_QP);
    if (n) {
        while (n < 5 && hevc_cabac_decision(c, H_QP + 1))
            ++n;
        if (n == 5)
            n += hevc_eg(c, 0, 5);
    }
    unsigned sign = n != 0 && hevc_cabac_bypass(c);
    if (n > 25 + sign) {
        c->bits.error = HEVC_INVALID;
        return;
    }
    j->qg_delta = sign ? -(int)n : (int)n;
    j->qp = (j->qg_pred + j->qg_delta + 52) % 52;
    j->qg_coded = 1;
}

static unsigned chroma_qp(const HevcJob *j, unsigned comp)
{
    static const uint8_t map[14] = {29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37};
    int q = hevc_clip(j->qp + j->slice->chroma_qp[comp] + j->slice->pps->chroma_qp[comp], 0, 57);
    return q < 30 ? q : q <= 43 ? map[q - 30] : q - 6;
}

static void transform_block(HevcJob *j, const HevcCu *cu, unsigned x, unsigned y,
                            unsigned log2, unsigned comp)
{
    HevcTb t = {x, y, comp, log2, 1, 0, comp ? chroma_qp(j, comp - 1) : j->qp};
    unsigned mode = comp ? cu->pu[0].chroma_mode : hevc_cell(j, x, y)->mode;
    hevc_residual(j, cu, &t, mode);
    if (!j->cabac.bits.error && j->sink.tb)
        j->sink.tb(j->sink.opaque, &t, j->levels);
}

static void transform(HevcJob *j, const HevcCu *cu, unsigned x, unsigned y, unsigned log2,
                      unsigned depth, unsigned max_depth, unsigned inherited, unsigned idx)
{
    const HevcSps *s = j->slice->sps;
    HevcCabac *c = &j->cabac;
    unsigned intra = cu->pred == HEVC_INTRA, split;
    unsigned intra_split = intra && cu->part == HEVC_NxN;
    if (log2 <= s->max_tb && log2 > s->min_tb && depth < max_depth &&
        !(intra_split && depth == 0)) {
        split = hevc_cabac_decision(c, H_SPLIT_TU + 5 - log2);
    } else {
        split = log2 > s->max_tb || (depth == 0 &&
                (intra_split || (!intra && cu->part != HEVC_2Nx2N && s->inter_depth == 0)));
    }
    unsigned chroma = inherited;
    if (log2 > 2) {
        chroma = 0;
        for (unsigned i = 1; i <= 2; ++i)
            if ((depth == 0 || (inherited & (1u << i))) &&
                hevc_cabac_decision(c, H_CBF_C + depth))
                chroma |= 1u << i;
    }
    if (split) {
        unsigned half = 1u << (log2 - 1);
        for (unsigned i = 0; i < 4 && !c->bits.error; ++i)
            transform(j, cu, x + (i & 1) * half, y + (i >> 1) * half,
                      log2 - 1, depth + 1, max_depth, chroma, i);
        return;
    }
    unsigned luma = 1;
    if (intra || depth || chroma)
        luma = hevc_cabac_decision(c, H_CBF_Y + (depth == 0));
    if (luma || chroma)
        delta_qp(j);
    unsigned components = log2 > 2 || idx == 3 ? 7 : 1;
    unsigned cbf = components & (chroma | luma);
    HevcTu tu = {x, y, log2, components, cbf, intra};
    if (!c->bits.error && j->sink.tu)
        j->sink.tu(j->sink.opaque, &tu);
    if (cbf & 1)
        transform_block(j, cu, x, y, log2, 0);
    if (log2 == 2) {
        x &= ~7u;
        y &= ~7u;
    }
    for (unsigned i = 1; i <= 2 && !c->bits.error; ++i)
        if (cbf & (1u << i))
            transform_block(j, cu, x, y, log2 > 2 ? log2 - 1 : 2, i);
}

static void pcm(HevcJob *j, const HevcCu *cu)
{
    HevcBits *b = &j->cabac.bits;
    uint32_t start = b->pos;
    if (hevc_bits(b, (0u - b->pos) & 7))
        b->error = HEVC_INVALID;
    unsigned count = 1u << (2 * cu->log2_size);
    for (unsigned i = 0; i < count + count / 2 && !b->error; ++i)
        j->pcm[i] = hevc_bits(b, j->slice->sps->pcm_depth[i >= count]);
    j->pcm_bits += b->pos - start;
    if (!b->error && j->sink.pcm)
        j->sink.pcm(j->sink.opaque, cu, j->pcm);
    hevc_cabac_restart(&j->cabac);
}

__attribute__((optimize("O2")))
static void coding_unit(HevcJob *j, unsigned x, unsigned y, unsigned log2, unsigned depth,
                        const HevcCell *left, const HevcCell *above)
{
    HevcCu cu;
    hevc_clear(&cu, sizeof(cu));
    cu.x = x;
    cu.y = y;
    cu.log2_size = log2;
    for (unsigned i = 0; i < 4; ++i) {
        cu.pu[i].ref[0] = cu.pu[i].ref[1] = -1;
        cu.pu[i].luma_mode = cu.pu[i].chroma_mode = 1;
    }
    const HevcSlice *s = j->slice;
    HevcCabac *c = &j->cabac;
    init_qg(j, &cu);
    cu.qp = j->qp;
    cu.bypass = s->pps->bypass && hevc_cabac_decision(c, H_BYPASS);
    cu.pred = HEVC_INTRA;
    if (s->type != HEVC_I) {
        unsigned skip = hevc_cabac_decision(c, H_SKIP + (left && left->skip) +
                                             (above && above->skip));
        cu.pred = skip ? HEVC_SKIP : hevc_cabac_decision(c, H_PRED_MODE) ? HEVC_INTRA : HEVC_INTER;
    }
    if (cu.pred != HEVC_SKIP && (cu.pred != HEVC_INTRA || log2 == s->sps->min_cb))
        cu.part = part_mode(j, &cu);
    if (cu.pred == HEVC_INTRA) {
        cu.pcm = cu.part == HEVC_2Nx2N && s->sps->pcm &&
                 log2 >= s->sps->min_pcm && log2 <= s->sps->max_pcm &&
                 hevc_cabac_terminate(c);
        if (cu.pcm) {
            cu.pu_count = 1;
            pcm(j, &cu);
        } else {
            intra_predict(j, &cu);
        }
    } else {
        inter_predict(j, &cu, depth);
    }
    if (cu.pred != HEVC_SKIP && !cu.pcm && !c->bits.error) {
        cu.root_cbf = cu.pred == HEVC_INTRA || (cu.part == HEVC_2Nx2N && cu.pu[0].merge) ||
                      hevc_cabac_decision(c, H_ROOT_CBF);
        if (cu.root_cbf) {
            unsigned max_depth = cu.pred == HEVC_INTRA ?
                s->sps->intra_depth + (cu.part == HEVC_NxN) : s->sps->inter_depth;
            transform(j, &cu, x, y, log2, 0, max_depth, 0, 0);
        }
    }
    if (c->bits.error)
        return;
    cu.qp = j->qp;
    unsigned n = 1u << log2, nx = n >> 2;
    uint8_t is_skip = cu.pred == HEVC_SKIP;
    uint8_t is_pcm = cu.pcm;
    for (unsigned by = y; by < y + n; by += 4) {
        HevcCell *row = hevc_cell(j, x, by);
        for (unsigned kx = 0; kx < nx; ++kx) {
            row[kx].qp = cu.qp;
            row[kx].skip = is_skip;
            if (is_pcm) {
                row[kx].intra = 1;
                row[kx].mode = 1;
            }
            row[kx].depth = depth;
            row[kx].ready = 1;
        }
    }
    if (j->sink.cu)
        j->sink.cu(j->sink.opaque, &cu);
}

static void quadtree(HevcJob *j, unsigned x, unsigned y, unsigned log2, unsigned depth)
{
    const HevcSps *s = j->slice->sps;
    unsigned n = 1u << log2;
    const HevcCell *left = hevc_neighbor(j, (int)x - 1, y);
    const HevcCell *above = hevc_neighbor(j, x, (int)y - 1);
    unsigned split = log2 > s->min_cb;
    if (split && x + n <= s->width && y + n <= s->height)
        split = hevc_cabac_decision(&j->cabac, H_SPLIT + (left && left->depth > depth) +
                                    (above && above->depth > depth));
    if (!split) {
        coding_unit(j, x, y, log2, depth, left, above);
        return;
    }
    for (unsigned i = 0; i < 4 && !j->cabac.bits.error; ++i) {
        unsigned bx = x + (i & 1) * n / 2, by = y + (i >> 1) * n / 2;
        if (bx < s->width && by < s->height)
            quadtree(j, bx, by, log2 - 1, depth + 1);
    }
}

void hevc_job_save(const HevcJob *j, HevcSync *save)
{
    hevc_copy(save->model, j->cabac.model, sizeof(save->model));
    save->qp = j->qp;
}

HevcStatus hevc_job_start(HevcJob *j, const HevcSlice *s, const HevcSubstream *stream,
                          HevcSource *rbsp, const HevcPicture *picture, const HevcDpb *dpb,
                          const HevcSink *sink, const HevcSync *seed)
{
    uint32_t count = s->sps->cols * s->sps->rows;
    if (!picture->cell || !picture->ctu || picture->ctu_count < count ||
        picture->cell_count < ((s->sps->width + 3) >> 2) * (1u << (s->sps->ctb - 1)))
        return HEVC_SPACE;
    if (stream->first_ts >= stream->limit_ts || stream->limit_ts > count)
        return HEVC_INVALID;
    uint32_t rs = hevc_ts_to_rs(s, stream->first_ts), bounds[4];
    hevc_tile_bounds(s, rs, bounds);
    unsigned x = rs % s->sps->cols, y = rs / s->sps->cols;
    unsigned tile_start = x == bounds[0] && y == bounds[2];
    unsigned row_start = s->pps->wpp && x == bounds[0];
    unsigned dependent = s->dependent && !tile_start && !row_start && rs == s->address;
    unsigned synchronize = hevc_wpp_source(s, stream->first_ts) != HEVC_NO_CTU;
    if ((dependent || synchronize) && !seed)
        return HEVC_ORDER;
    hevc_clear(j, offsetof(HevcJob, levels));
    j->slice = s;
    j->picture = *picture;
    j->dpb = dpb;
    if (sink)
        j->sink = *sink;
    j->stream = *stream;
    j->next_ts = stream->first_ts;
    j->independent_ts = hevc_rs_to_ts(s, s->independent_address);
    j->row_start = bounds[0];
    j->row_end = bounds[1];
    j->tile_top = bounds[2];
    j->qg_x = j->qg_y = UINT32_MAX;
    j->qp = dependent ? seed->qp : s->qp;
    j->cabac.bits.src = rbsp;
    j->cabac.bits.base = stream->data_off;
    j->cabac.bits.size = stream->size;
    if (dependent || synchronize) {
        hevc_copy(j->cabac.model, seed->model, sizeof(seed->model));
    } else {
        unsigned type = s->type == HEVC_I ? 0 : (s->type == HEVC_P ? 1 : 2);
        if (type && s->cabac_init)
            type = 3 - type;
        hevc_cabac_models(&j->cabac, type, s->qp);
    }
    j->low_delay = 1;
    for (unsigned l = 0; l < 2; ++l)
        for (unsigned i = 0; i < s->refs[l]; ++i)
            if (s->list[l][i].poc > s->poc)
                j->low_delay = 0;
    if (s->tmvp && s->type != HEVC_I) {
        if (!dpb)
            return HEVC_REFERENCE;
        j->collocated = hevc_reference(dpb, s->list[s->col_list][s->col_index].poc);
        if (!j->collocated)
            return HEVC_REFERENCE;
    }
    hevc_cabac_restart(&j->cabac);
    return j->cabac.bits.error;
}

static HevcStatus end_substream(const HevcCabac *c, unsigned last)
{
    HevcBits b = c->bits;
    if (b.error || !b.pos ||
        ((hevc_src_byte(b.src, b.base + ((b.pos - 1) >> 3)) >> (7 - ((b.pos - 1) & 7))) & 1) != 1)
        return HEVC_INVALID;
    unsigned padding = hevc_bits(&b, (0u - b.pos) & 7);
    if (b.error || padding || (!last && b.pos / 8 != b.size))
        return HEVC_INVALID;
    for (uint32_t i = b.pos / 8; i < b.size; ++i)
        if (hevc_src_byte(b.src, b.base + i) != 0)
            return HEVC_INVALID;
    return HEVC_END;
}

__attribute__((optimize("O2")))
HevcStatus hevc_job_ctu(HevcJob *j, HevcSync *wpp_save)
{
    if (j->done)
        return HEVC_END;
    HevcCabac *c = &j->cabac;
    if (c->bits.error)
        return c->bits.error;
    const HevcSlice *s = j->slice;
    uint32_t rs = hevc_ts_to_rs(s, j->next_ts);
    unsigned x = rs % s->sps->cols, y = rs / s->sps->cols;
    j->rs = rs;
    j->x0 = x << s->sps->ctb;
    j->y0 = y << s->sps->ctb;
    HevcCtu *ctu = ctu_state(j, rs);
    hevc_clear(ctu, sizeof(*ctu));
    unsigned side = 1u << s->sps->ctb;
    unsigned right = s->sps->width - j->x0;
    unsigned width = right < side ? right : side;
    for (unsigned yy = 0; yy < side; yy += 4)
        hevc_clear(hevc_cell(j, j->x0, j->y0 + yy), ((width + 3) >> 2) * sizeof(HevcCell));
    if (s->sao[0] || s->sao[1]) {
        sao(j, &ctu->sao);
        if (j->sink.sao)
            j->sink.sao(j->sink.opaque, rs, &ctu->sao);
    }
    quadtree(j, j->x0, j->y0, s->sps->ctb, 0);
    if (c->bits.error)
        return c->bits.error;
    unsigned end = hevc_cabac_terminate(c);
    ++j->next_ts;
    unsigned limit = j->next_ts == j->stream.limit_ts;
    HevcStatus status = HEVC_OK;
    if (end) {
        status = j->stream.last ? end_substream(c, 1) : HEVC_INVALID;
    } else if (limit) {
        status = !j->stream.last && hevc_cabac_terminate(c) ?
                 end_substream(c, 0) : HEVC_INVALID;
    }
    if (c->bits.error)
        return c->bits.error;
    if (status != HEVC_OK && status != HEVC_END) {
        c->bits.error = status;
        return status;
    }
    if (s->pps->wpp && x == j->row_start + 1 && wpp_save)
        hevc_job_save(j, wpp_save);
    ctu->slice_tag = s->independent_address + 1;
    ++j->ctus;
    j->done = status == HEVC_END;
    return status;
}
