// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "tile_internal.h"

static unsigned spatial_segment(Tile *s, const Block *b) {
    int up = b->above ? b->above->segment : -1;
    int left = b->left ? b->left->segment : -1;
    int corner = up >= 0 && left >= 0 ? cell(s, b->row - 1, b->col - 1)->segment : -1;
    unsigned ref = (unsigned)(up < 0 ? left < 0 ? 0 : left : left < 0 || corner == up ? up : left);
    if (b->mode.skip) return ref;
    unsigned ctx = corner < 0 ? 0 : up == left && up == corner ? 2 : up == left || up == corner || left == corner;
    unsigned diff = symbol(s, s->cdf->mode.Segment_Id[ctx], 8);
    unsigned n = s->f->last_seg + 1;
    if (diff >= n || ref >= n) {
        fail(s, AV1_INVALID);
        return 0;
    }
    if (!ref) return diff;
    if (ref == n - 1) return n - diff - 1;
    unsigned nearest_end = av1_min(ref, n - ref - 1);
    if (diff > 2 * nearest_end) return ref <= nearest_end ? diff : n - diff - 1;
    return diff & 1 ? ref + ((diff + 1) >> 1) : ref - (diff >> 1);
}

static unsigned collocated_segment(const Tile *s, const Block *b) {
    if (s->f->primary == 7) return 0;
    unsigned slot = s->f->refs[s->f->primary];
    if (s->state->ref_rows[slot] != s->f->mi_rows || s->state->ref_cols[slot] != s->f->mi_cols)
        return 0;
    unsigned seg = 7;
    for (unsigned j = b->row; j < av1_min(b->row + b->bh, s->f->mi_rows); ++j)
        for (unsigned i = b->col; i < av1_min(b->col + b->bw, s->f->mi_cols); ++i)
            seg = av1_min(seg, Samples(segment_map(s->state->history_slot[slot]))[cell_index(s, j, i)]);
    return seg;
}

static unsigned segment(Tile *s, Block *b) {
    if (!s->f->segmented) return 0;
    if (intra_frame(s)) return spatial_segment(s, b);
    unsigned pred = collocated_segment(s, b);
    if (!s->f->update_map) return pred;
    if (s->f->temporal_map && !b->mode.skip) {
        unsigned ctx = (b->above ? b->above->seg_pred : 0) + (b->left ? b->left->seg_pred : 0);
        b->mode.seg_pred = (uint8_t)symbol(s, s->cdf->mode.Segment_Id_Predicted[ctx], 2);
        if (b->mode.seg_pred) return pred;
    }
    return spatial_segment(s, b);
}

static int small_delta(Tile *s, uint16_t *cdf) {
    unsigned magnitude = symbol(s, cdf, 4);
    if (magnitude == 3) {
        unsigned n = 1 + literal(s, 3);
        magnitude = (1u << n) + 1 + literal(s, n);
    }
    return magnitude && literal(s, 1) ? -(int)magnitude : (int)magnitude;
}

static void cdef_and_deltas(Tile *s, const Block *b) {
    if (!b->mode.skip && !s->f->coded_lossless && !s->f->intrabc && s->parser->seq.cdef) {
        unsigned y = (b->row - s->sb_row) / 16, x = (b->col - s->sb_col) / 16;
        if (s->cdef[y][x] == 255) {
            unsigned index = literal(s, s->f->cdef_bits);
            for (unsigned i = y; i < y + av1_max(1, b->bh / 16); ++i)
                for (unsigned j = x; j < x + av1_max(1, b->bw / 16); ++j)
                    s->cdef[i][j] = (uint8_t)index;
        }
    }
    if (s->deltas && !(b->mode.skip && b->bw == s->sb && b->bh == s->sb)) {
        Av1Cdfs *cdf = s->cdf;
        s->q = av1_clip(s->q + small_delta(s, cdf->mode.Delta_Q) * (1 << s->f->delta_q_res), 1, 255);
        if (s->f->delta_lf) {
            unsigned count = s->f->delta_lf_multi ? s->parser->seq.monochrome ? 2 : 4 : 1;
            for (unsigned i = 0; i < count; ++i) {
                uint16_t *model = s->f->delta_lf_multi ? cdf->delta_lf[i] : cdf->mode.Delta_Lf;
                int delta = small_delta(s, model) * (1 << s->f->delta_lf_res);
                s->lf[i] = av1_clip(s->lf[i] + delta, -63, 63);
            }
        }
    }
    s->deltas = 0;
}

static void intra_modes(Tile *s, Block *b) {
    unsigned y, uv = 0;
    Av1ModeCdf *cdf = &s->cdf->mode;
    if (intra_frame(s)) {
        unsigned up_mode = b->above && !b->above->inter ? b->above->mode : 0;
        unsigned left_mode = b->left && !b->left->inter ? b->left->mode : 0;
        unsigned up = s->t->Intra_Mode_Context[up_mode], left = s->t->Intra_Mode_Context[left_mode];
        y = symbol(s, cdf->Intra_Frame_Y_Mode[up][left], 13);
    } else {
        y = symbol(s, cdf->Y_Mode[s->t->Size_Group[b->size]], 13);
    }
    b->mode.mode = (uint8_t)y;
    if (b->size >= BLOCK_8X8 && y > AV1_DC && y <= AV1_D67)
        b->angle[0] = (int8_t)((int)symbol(s, cdf->Angle_Delta[y - 1], 7) - 3);
    if (b->chroma) {
        unsigned cfl = b->lossless ? plane_block(s, b->size, 1) == BLOCK_4X4 : av1_max(b->bw, b->bh) <= 8;
        uv = cfl ? symbol(s, cdf->Uv_Mode_Cfl_Allowed[y], 14)
                 : symbol(s, cdf->Uv_Mode_Cfl_Not_Allowed[y], 13);
        if (uv == AV1_CFL) {
            unsigned joint = symbol(s, cdf->Cfl_Sign, 8) + 1;
            unsigned u = joint / 3, v = joint % 3;
            if (u) {
                int a = 1 + (int)symbol(s, cdf->Cfl_Alpha[3 * (u - 1) + v], 16);
                b->alpha[0] = (int8_t)(u == 1 ? -a : a);
            }
            if (v) {
                int a = 1 + (int)symbol(s, cdf->Cfl_Alpha[3 * (v - 1) + u], 16);
                b->alpha[1] = (int8_t)(v == 1 ? -a : a);
            }
        }
        if (b->size >= BLOCK_8X8 && uv > AV1_DC && uv <= AV1_D67)
            b->angle[1] = (int8_t)((int)symbol(s, cdf->Angle_Delta[uv - 1], 7) - 3);
    }
    b->mode.uv = (uint8_t)uv;
    if (s->f->screen && b->size >= BLOCK_8X8 && av1_max(b->bw, b->bh) <= 16)
        av1_read_palette(s, b);
    if (s->parser->seq.filter_intra && !y && !b->palette[0] && av1_max(b->bw, b->bh) <= 8) {
        if (symbol(s, cdf->Filter_Intra[b->size], 2))
            b->filter_intra = (int)symbol(s, cdf->Filter_Intra_Mode, 5);
    }
}

void av1_read_modes(Tile *s, Block *b) {
    Av1ModeCdf *cdf = &s->cdf->mode;
    unsigned skip_flags = s->f->seg_preskip;
    if (skip_flags) b->mode.segment = (uint8_t)segment(s, b);
    unsigned forced_skip = feature(s, b, 6);
    if (!intra_frame(s) && s->f->skip_mode && b->bw >= 2 && b->bh >= 2 &&
        !forced_skip && !feature(s, b, 5) && !feature(s, b, 7)) {
        unsigned ctx = (b->above ? b->above->skip_mode : 0) + (b->left ? b->left->skip_mode : 0);
        b->mode.skip_mode = (uint8_t)symbol(s, cdf->Skip_Mode[ctx], 2);
    }
    unsigned ctx = (b->above ? b->above->skip : 0) + (b->left ? b->left->skip : 0);
    b->mode.skip = forced_skip || b->mode.skip_mode || symbol(s, cdf->Skip[ctx], 2);
    if (!skip_flags) b->mode.segment = (uint8_t)segment(s, b);
    b->lossless = s->f->lossless[b->mode.segment];
    cdef_and_deltas(s, b);
    if (intra_frame(s)) {
        b->intrabc = s->f->intrabc && symbol(s, cdf->Intrabc, 2);
        b->mode.inter = (uint8_t)b->intrabc;
    } else if (b->mode.skip_mode) {
        b->mode.inter = 1;
    } else if (feature(s, b, 5)) {
        b->mode.inter = s->f->segments.value[b->mode.segment][5] != REF_INTRA;
    } else if (feature(s, b, 7)) {
        b->mode.inter = 1;
    } else {
        unsigned u = b->above && !b->above->ref[0], l = b->left && !b->left->ref[0];
        ctx = b->above && b->left ? (u && l ? 3 : u || l) : (u || l ? 2 : 0);
        b->mode.inter = (uint8_t)symbol(s, cdf->Is_Inter[ctx], 2);
    }
    if (b->mode.inter) av1_read_inter(s, b);
    else intra_modes(s, b);
}
